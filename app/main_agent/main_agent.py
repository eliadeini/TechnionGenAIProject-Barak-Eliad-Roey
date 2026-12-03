"""Main Agent.

The Main Agent is a single LLM bound to four tools -- one per Advisor
(Exit, Scheduling, Info), and request_human. On each turn, the model itself decides whether to
answer directly (for small/basic questions) or call the relevant Advisor
tool, which routes to that Advisor to do the real work.

Every Advisor is exposed with as_tool() and reads the complete conversation of the
session from the shared memory store (app.memory). Its structured answer is stashed
with remember_result(), and handle_turn reads it back with get_last_result(): the
action of the turn follows the Advisors' verdicts, not the wording of the LLM.
What must not depend on the model (times copied from the calendar, booking a free
slot, a goodbye only when it is the end) is checked in code; a problem gives the
model one more try with a note, then a human takes over.
"""
import re
from datetime import datetime
from pathlib import Path

from langchain_core.tools import tool

from app.base_agent.base_agent import BaseAgent
from app.memory import ConversationStore
from app.schemas import Action, AgentDecision

PROMPT_FILE = Path(__file__).with_name("main_agent.txt")
FALLBACK = "Thanks! A recruiter will get back to you shortly."

# a time in an SMS: 3 PM, 3pm, 3 p.m., 15:00, noon, 3 o'clock, Monday
TIME = re.compile(r"\d\s?[ap]\.?m\b|\d:\d\d|\bnoon\b|o.clock|(sun|mon|tues|wednes|thurs|fri|satur)day", re.IGNORECASE)


class MainAgent(BaseAgent):
    """Single LLM + tool-calling agent that consults the Advisors as tools."""

    def __init__(self, exit_advisor, scheduling_advisor, info_advisor, llm=None, verbose=False, memory=None, **kwargs):
        self.exit_advisor = exit_advisor
        self.scheduling_advisor = scheduling_advisor
        self.info_advisor = info_advisor
        self.advisors = {"info": info_advisor, "scheduling": scheduling_advisor, "exit": exit_advisor}
        self.memory = memory or ConversationStore()
        for advisor in self.advisors.values():
            advisor.memory = self.memory   # every advisor reads the same conversations
        self._session, self._now, self._dry_run = None, None, False
        self._hand_off, self._hand_off_reason, self._exit_by_code = False, "", False
        super().__init__(tools=self._build_tools(), system_prompt=PROMPT_FILE.read_text(encoding="utf-8"),
                         llm=llm, verbose=verbose, **kwargs)
        self.executor.max_iterations = 5

    @property
    def conversations(self):
        return self.memory.conversations

    @property
    def booked(self):
        return self.memory.booked

    def _build_tools(self):
        """Wrap each Advisor as a tool the main LLM can call directly (BaseAgent.as_tool).

        get_session_id returns the session of the current turn, so every Advisor answers
        for the right candidate. The `question` the LLM writes tells what it wants to know;
        the Advisor itself reads the complete conversation of the session.
        """
        session = lambda: self._session   # noqa: E731

        @tool("request_human")
        def request_human(reason: str) -> str:
            """Use when the candidate complains, raises a legal or personal matter, or asks for a person. A recruiter will take over."""
            self._hand_off, self._hand_off_reason = True, reason
            return "A recruiter will take over this conversation. Write a short polite SMS that says so."

        return [
            self.info_advisor.as_tool(
                name="ask_knowledge_base",
                description="Use for any question about the company: services, policies, job descriptions. "
                            "Pass the user's question; the Info Advisor reads the whole conversation and returns "
                            "facts from the job description and a suggested next message.",
                get_session_id=session,
            ),
            self.scheduling_advisor.as_tool(
                name="schedule_appointment",
                description="Use when the user wants to book an appointment, or when an interview may be relevant. "
                            "Pass the request; the Scheduling Advisor reads the whole conversation, including any "
                            "preferred date, and returns the free times or confirms the time the candidate chose.",
                get_session_id=session,
            ),
            self.exit_advisor.as_tool(
                name="decide_whether_to_finish_conversation",
                description="Use every time you need to decide if the conversation with the user should be ended. "
                            "Returns should_end.",
                get_session_id=session,
            ),
            request_human,
        ]

    def load_conversation(self, session_id, turns):
        """Puts an existing conversation into the memory (used by the evaluation)."""
        self.memory.load(session_id, turns)
        history = self._get_history(session_id)
        history.clear()
        for t in turns:
            if t["speaker"] == "candidate":
                history.add_user_message(t["text"])
            else:
                history.add_ai_message(t["text"])

    def handle_turn(self, session_id, text, now=None, dry_run=False):
        """Handle one turn of the conversation for `session_id`. It handles only conversations that started
        by the user, and not responses of other agents.
        now: the time of the message, local time (tests and the UI set it). dry_run=True decides without booking."""
        now = now or datetime.now()
        self.memory.add(session_id, "candidate", text, now)
        if session_id in self.memory.handed_off:
            # a recruiter took over in an earlier turn: the message waits for them, the bot sends nothing
            self._get_history(session_id).add_user_message(text)
            return AgentDecision(action=Action.CONTINUE, reply_text="", needs_human=True,
                                 reasoning="a recruiter already took over: the bot does not answer")
        self._session, self._now, self._dry_run = session_id, now, dry_run
        self._hand_off, self._hand_off_reason, self._exit_by_code = False, "", False
        for advisor in self.advisors.values():
            advisor.forget_result(session_id)   # the advisors answer again in every turn
        history = self._get_history(session_id)

        # two attempts: if the code finds a problem, the Main Agent gets a note about it and answers again.
        # The advisors are not asked again: their answers of this turn stay stashed (get_last_result).
        note = ""
        for _ in range(2):
            message = f"{text}\n\n[Note to the agent: {note}]" if note else text
            # Send the candidate's message to the LLM. It decides itself, based on the prompt + the bound tools,
            # whether to answer directly or call one of the Advisor tools.
            try:
                response = self.runnable.invoke({"input": message}, config={"configurable": {"session_id": session_id}})
            except Exception:
                self.memory.turns(session_id).pop()   # no SMS was sent: the candidate can send the message again
                raise
            del history.messages[-2:]   # the memory keeps the SMS that was really sent (below)
            # the Main Agent's own final completion, after seeing the Advisors' answers (the tool observations)
            reply_text = response["output"].replace("\u202f", " ").strip()   # narrow spaces of the human data
            if reply_text.startswith("Agent stopped due to"):
                reply_text = ""   # the AgentExecutor stopped at max_iterations: there is no SMS
            action = self._action()
            note = self._find_problem(action, reply_text)
            if not note:
                break

        if note:
            decision = AgentDecision(action=Action.CONTINUE, reply_text=FALLBACK, needs_human=True, consulted=self._consulted(),
                                     reasoning=f"Two answers with a problem: {note}")
        else:
            decision = self._book(AgentDecision(action=action, reply_text=reply_text, needs_human=self._hand_off,
                                                consulted=self._consulted(), reasoning=self._reasoning()))

        history.add_user_message(text)
        history.add_ai_message(decision.reply_text)
        self.memory.add(session_id, "recruiter", decision.reply_text, now)
        if decision.needs_human:
            self.memory.handed_off.add(session_id)
        return decision

    # ---------- the advisors' verdicts of this turn ----------

    def _asked(self, name):
        return self.advisors[name].was_consulted(self._session)

    def _result(self, name):
        return self.advisors[name].get_last_result(self._session)

    def _consulted(self):
        return [name for name in ("info", "scheduling", "exit") if self._asked(name)]

    def _reasoning(self):
        parts = []
        for name in self._consulted():
            result = self._result(name)
            if result is None:
                parts.append(f"{name}: no answer")
            elif name == "scheduling":
                parts.append(f"scheduling: {result.status or result.decision}")
            elif name == "info":
                parts.append(f"info: {result.decision}")
            else:
                by_code = " (asked by the code)" if self._exit_by_code else ""
                parts.append(f"exit: {'End' if result.should_end else 'Stay'}{by_code}")
        if self._hand_off:
            parts.append(f"a recruiter takes over: {self._hand_off_reason}")
        return "; ".join(parts)

    def _action(self):
        """The action follows the Advisors' structured verdicts: the Scheduling Advisor's confirmed slot -> end,
        free times to offer -> schedule; otherwise _should_end -> end or continue."""
        if self._hand_off:
            return Action.CONTINUE
        scheduling, info = self._result("scheduling"), self._result("info")
        # a question in the candidate's message: the Info Advisor needed facts, or the Scheduling Advisor saw one
        # next to the chosen time (the Main Agent does not always ask the Info Advisor about an unknown fact)
        open_question = (info is not None and info.decision == "info_needed") or (scheduling is not None and scheduling.question)

        # the candidate is choosing a time: SQL shows if it is the end (an advisor that failed is not a proof)
        if self._asked("scheduling") and (scheduling is None or scheduling.decision in ("Sched", "No answer")):
            if scheduling is not None and scheduling.confirmed and not open_question:
                return Action.END
            if scheduling is not None and scheduling.status in ("offer", "not available"):
                return Action.SCHEDULE
            return Action.CONTINUE   # an open question first, no free slots, or the advisor failed

        return Action.END if self._should_end(scheduling, open_question) else Action.CONTINUE

    def _should_end(self, scheduling, open_question):
        """The Scheduling Advisor first checks if the candidate wants to stop: its "too early" (still describing
        experience) or "open question" says no, so the conversation goes on whoever asked the Exit Advisor.
        On the first SMS "too early" can come from a question about experience only, so there an Exit Advisor that
        the Main Agent asked decides. The code asks the Exit Advisor only if the other advisors do not already
        show what it would answer."""
        status = scheduling.status if scheduling else None
        if status == "open question" or (status == "too early" and (self._previous_sms() or not self._asked("exit"))):
            return False
        if not self._asked("exit"):
            if open_question and not status:   # the candidate asked a question
                return False
            self.exit_advisor.ask("Should the conversation end?", session_id=self._session)
            self._exit_by_code = True
        result = self._result("exit")
        return result is not None and result.should_end

    # ---------- the rules that must not depend on the model ----------

    def _find_problem(self, action, reply_text):
        """A note for the Main Agent; an empty text = no problem. Three checks: there is an SMS; the SMS fits the
        action (a question to go on, except on a hand-off; none at the end, except with a time the calendar agreed);
        it holds the Scheduling Advisor's times exactly as written (other times beside them are not checked), and
        without a calendar answer a time in it is allowed only when the conversation goes on and the bot's last
        SMS had it."""
        if not reply_text:
            return "Finish the turn: write the SMS to the candidate."
        scheduling = self._result("scheduling")
        status = scheduling.status if scheduling else None

        # the code decided the action from the advisors: the SMS must say the same
        if action == Action.END and status != "agreed" and "?" in reply_text:
            return ("It is the time to end. If the candidate wants an interview, consult the Scheduling Advisor. "
                    "If not, say goodbye politely, without a question.")
        if action == Action.CONTINUE and "?" not in reply_text and not self._hand_off:
            if scheduling is not None and scheduling.confirmed and scheduling.question:
                return (f"The candidate chose a time and also asked a question: answer it, and end by asking if they "
                        f"want {scheduling.reply_text}. Do not confirm it yet.")
            return "It is not the time to end the conversation. Answer, and ask the candidate a question to go on."

        # the calendar's times are copied into the SMS
        times = scheduling.reply_text if scheduling else ""
        if action == Action.SCHEDULE or (action == Action.END and status == "agreed") or TIME.search(reply_text):
            if not times:
                # the times of the bot's last SMS came from the calendar: the candidate is still asking about them
                previous = self._previous_sms().lower()
                if action == Action.CONTINUE and previous and all(m.group(0).lower() in previous for m in TIME.finditer(reply_text)):
                    return ""
                return "The calendar did not confirm this time. Consult the Scheduling Advisor, or do not write a time."
            if times not in reply_text:
                return f"Write these times exactly like this: {times}"
        return ""

    def _previous_sms(self):
        """The bot's SMS before the candidate's current message ("" at the start of the conversation)."""
        sent = [t["text"] for t in self.memory.turns(self._session)[:-1] if t["speaker"] == "recruiter"]
        return sent[-1] if sent else ""

    def _book(self, decision):
        """An agreed time is booked only if it is still free."""
        scheduling = self._result("scheduling")
        if decision.action != Action.END or not scheduling or not scheduling.confirmed:
            return decision

        slot = scheduling.proposed_slots[0]
        if slot == self.booked.get(self._session) or self._dry_run:   # already this candidate's / evaluation
            decision.booked_slot = slot
        elif self.scheduling_advisor.book(slot):
            if self._session in self.booked:   # the candidate moved the interview: the old slot is free again
                self.scheduling_advisor.release(self.booked[self._session])
            self.booked[self._session] = slot
            decision.booked_slot = slot
        else:
            # another candidate took the slot a moment ago: offer the nearest ones instead
            other = self.scheduling_advisor.find_slots(self._now, days=[slot[:10]], hours=[slot[11:]])
            self.scheduling_advisor.remember_result(self._session, other)
            decision.reasoning = self._reasoning()
            if other.proposed_slots:
                reply = f"Sorry, that time was just taken. Could you meet on {other.reply_text}?"
                return decision.model_copy(update={"action": Action.SCHEDULE, "reply_text": reply})
            return decision.model_copy(update={"action": Action.CONTINUE, "reply_text": FALLBACK, "needs_human": True})
        return decision
