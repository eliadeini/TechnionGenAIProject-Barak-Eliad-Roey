"""Main Agent.

The Main Agent is a single LLM bound to three tools -- one per Advisor
(Exit, Scheduling, Info). On each turn, the model itself decides whether to
answer directly (for small/basic questions) or call the relevant Advisor
tool, which routes to that Advisor to do the real work.
"""
import json
from contextvars import ContextVar
from datetime import datetime

from langchain_core.messages import AIMessage, SystemMessage

from app.base_agent.base_agent import BaseAgent
from app.schemas import Action, AgentDecision
from app.tools.calendar_tools import book_slot, release_slot

SCHEDULING_TOOL = "schedule_appointment"
EXIT_TOOL = "decide_whether_to_finish_conversation"

# What AgentExecutor returns when the model keeps calling tools until max_iterations. It must never reach the candidate.
STOPPED = "Agent stopped"

# The model writes the SMS before anything is booked, so the calendar follows the SMS: an agreed slot is booked only if
# the SMS confirms it, and a booked slot is released if the SMS says there will be no interview. Without it a candidate
# who threatened to attack someone got "I can't confirm this interview" and the slot was booked all the same.
BOOKING_QUESTION = """The SMS below is a recruiter's reply to a job candidate. What does it tell the candidate about their interview? Answer with one word: booked, cancelled or other.
booked: the interview is booked or confirmed for a time. "You're confirmed for Thursday at 12 PM", "See you on Tuesday at 10".
cancelled: there will be no interview: it is cancelled, refused or not confirmed, or the candidate should not come.
other: anything else: a question, an offer of times, an answer about the job.

SMS: {sms}"""


def slot_of(result):
    """The agreed slot of a confirmed Scheduling result, as "YYYY-MM-DD HH:MM" (the format of `booked`)."""
    return f"{result.confirmed_date} {result.confirmed_time:%H:%M}"


SYSTEM_PROMPT = """You are the main agent of a company's chatbot system, built to manage recruiting for open jobs at the company.
People who would like to apply start a conversation with you by SMS. Your goal is to give them the information they ask for, and to schedule an interview.
You have 3 advisors:
1. Info Advisor: answers the candidate's questions that need data about the company or the open position.
2. Scheduling Advisor: gives scheduling information: the free interview times, and whether a time the candidate wants is free.
3. Exit Advisor: helps you decide whether to end the conversation.
Consult each advisor at most once per message, then write one short SMS to the candidate.
Offer only interview times that the Scheduling Advisor returned, and write their days as its reply_text does: with a year only when reply_text has one. Say that a time is free, or that it is the earliest or the latest free time, only if the Scheduling Advisor returned it.
Say that a time is taken, or that no time is free, only when the Scheduling Advisor's status is "not available" or "no free slots".
Questions about the calendar (which days are free, why a day or a time is not) are answered from the Scheduling Advisor's answer, its free_days and proposed_slots: consult it, and never say that you have no information about the calendar.
When the Scheduling Advisor's status is "agreed", the SMS confirms that interview time, unless the candidate wrote hate speech or a threat (see below).
Only the Scheduling Advisor decides whether the candidate's experience is enough for an interview: when the candidate tells you something new about their experience, consult it, also after a no. Never turn a candidate down yourself, and never give a number of years as the reason: the years in the job description are not a condition for an interview.
Do not invite a candidate to an interview before they described their own work with the main skill of the position (what they built and for how long), unless the Scheduling Advisor returned times: a general claim such as "experience in everything" is not enough, so ask about that skill (the Scheduling Advisor's reason names it).
If the candidate writes hate speech or threatens to hurt anyone, there will be no interview. If an interview was already booked (a "[Calendar: ... booked ...]" note in the conversation), it is cancelled: cancel it by saying so clearly in the SMS ("your interview is cancelled"). The calendar releases the slot when the SMS says that it is cancelled, so an SMS that does not say it leaves the slot booked. If nothing was booked, say only that there will be no interview. Do not go back to scheduling later in the conversation, even if they say it was a joke.
Always write the SMS in the language the candidate writes in.
The candidate's gender is unknown: in Hebrew, address them in the plural ("תרצו", "לכם"), never in the masculine or feminine singular."""


class MainAgent(BaseAgent):
    """Single LLM + tool-calling agent that consults the Advisors as tools."""

    def __init__(self, exit_advisor, scheduling_advisor, info_advisor, booked=None):
        """`booked`: session_id -> the slot that candidate booked ("YYYY-MM-DD HH:MM"). app/main.py passes the dict
        of its conversation store, which the Scheduling Advisor also reads, so a booked slot stays the candidate's."""
        self.exit_advisor = exit_advisor
        self.scheduling_advisor = scheduling_advisor
        self.info_advisor = info_advisor
        self.booked = booked if booked is not None else {}

        # Set per turn in handle_turn and read by the tool closures below, so each Advisor call is scoped to the
        # current candidate's session; the timestamp lets the Scheduling Advisor read "next Friday". A ContextVar,
        # not an attribute: two candidates' turns can run at the same time (app/main.py), each in its own thread
        self._turn = ContextVar(f"main_agent_turn_{id(self)}", default=(None, None))

        tools = [
            info_advisor.as_tool(
                name="ask_knowledge_base",
                description="Use for any question about the company or the open position. Pass the candidate's "
                            "question and its context.",
                get_session_id=lambda: self.current_session_id,
            ),
            scheduling_advisor.as_tool(
                name=SCHEDULING_TOOL,
                description="Use to get scheduling information: the free interview times, which days are free, or "
                            "whether a time the candidate asked for, suggested or accepted is free. Also when the "
                            "candidate lets you choose a time after an offer (\"you pick\", \"I give up, do what you "
                            "must\"): it chooses and checks the time.",
                get_session_id=lambda: self.current_session_id,
                get_timestamp=lambda: self.current_timestamp,
            ),
            exit_advisor.as_tool(
                name=EXIT_TOOL,
                description="Use to decide whether the conversation with the candidate should end. Always use it "
                            "when the candidate says they are not interested, took another job, or asks to stop.",
                get_session_id=lambda: self.current_session_id,
            ),
        ]
        super().__init__(tools=tools, system_prompt=SYSTEM_PROMPT)

    @property
    def current_session_id(self):
        """The session of the turn that runs in this thread (handle_turn)."""
        return self._turn.get()[0]

    @property
    def current_timestamp(self):
        """When the SMS of the turn that runs in this thread was sent."""
        return self._turn.get()[1]

    def handle_turn(self, session_id, text, timestamp):
        """One turn for `session_id`: the model answers, consulting the Advisors it needs; the action is decided from
        every Advisor it consulted (not only the first). The calendar follows the SMS: an agreed slot is booked here,
        by the Main Agent, only if the SMS confirms it, and a booked slot is released if the SMS says there will be
        no interview. `timestamp` is when `text` was sent (a datetime)."""
        self._turn.set((session_id, timestamp))   # this thread's turn; LangChain copies the context into the tools
        response = self.runnable.invoke({"input": text}, config={"configurable": {"session_id": session_id}})

        consulted = [action.tool for action, _ in response.get("intermediate_steps", [])]
        reply_text = response["output"]
        # each Advisor stashes its structured verdict for this session (None if it failed)
        scheduling = self.scheduling_advisor.get_last_result(session_id) if SCHEDULING_TOOL in consulted else None
        exit_verdict = self.exit_advisor.get_last_result(session_id) if EXIT_TOOL in consulted else None

        # no SMS: the model kept calling tools, or wrote nothing (an empty bubble in the app). It writes it from the
        # Advisors' answers, before the calendar reads it
        if reply_text.startswith(STOPPED) or not reply_text.strip():
            reply_text = self._rewrite(session_id, text, self._advice(scheduling=scheduling, exit=exit_verdict))

        agreed = slot_of(scheduling) if scheduling is not None and scheduling.confirmed else None
        held = self.booked.get(session_id)   # the slot this candidate booked before
        says = self._what_the_sms_says(reply_text) if agreed or held else None

        action, note = Action.CONTINUE, None
        if says == "cancelled":   # e.g. "I can't confirm this interview given your threat": nothing stays booked
            action, note = Action.END, self._cancel(session_id)
        elif agreed and (says == "booked" or agreed == held):
            booked, note = self._book(session_id, scheduling)
            if booked:
                action = Action.END
            else:   # taken by someone else since the Advisor checked it: offer the nearest free times instead
                scheduling = self._ask_scheduling_again(session_id)
                action = Action.SCHEDULE if scheduling is not None and scheduling.proposed_slots else Action.CONTINUE
                reply_text = self._rewrite(session_id, text, "The time the candidate chose was just taken by someone "
                                           "else. " + self._advice(scheduling=scheduling))
        elif agreed:   # the SMS asks first ("shall I book it?"): the time is still on offer
            action, note = Action.SCHEDULE, f"{agreed} not booked: the SMS did not confirm it"
        elif scheduling is not None and scheduling.proposed_slots:
            action = Action.SCHEDULE   # times were offered (sms_conversations.json labels this turn "schedule")
        elif scheduling is not None and scheduling.status in ("not qualified", "wants to stop"):
            # no work of their own with the position's main skill after two questions: the SMS declines politely. "wants to stop": not
            # interested any more, took another job, or asked to stop (bug 18: it stayed open without the Exit Advisor)
            action = Action.END
        elif exit_verdict is not None and exit_verdict.should_end:
            action = Action.END

        self._note_the_calendar(session_id, held)

        reasoning = "; ".join(filter(None, [
            f"advisors consulted: {', '.join(consulted) or 'none'}",
            scheduling and f"scheduling: {scheduling.status or scheduling.decision}",
            exit_verdict and f"exit: {exit_verdict.reply_text}",
            note,
        ]))
        return AgentDecision(action=action, reply_text=reply_text, reasoning=reasoning)

    def _book(self, session_id, result):
        """Books the agreed slot. Returns (True if the candidate holds it now, a note for the reasoning).
        If the candidate moved the interview, the slot they booked before is released."""
        slot = slot_of(result)
        previous = self.booked.get(session_id)
        if slot == previous:
            return True, f"{slot} was already booked by this candidate"   # e.g. "thanks!" after the booking
        if not book_slot(result.confirmed_date, result.confirmed_time):
            return False, f"{slot} was taken meanwhile"
        if previous:
            old = datetime.strptime(previous, "%Y-%m-%d %H:%M")
            release_slot(old.date(), old.time())
        self.booked[session_id] = slot
        return True, f"booked {slot}" + (f", released {previous}" if previous else "")

    def _note_the_calendar(self, session_id, held):
        """What this turn did in the calendar, as a system message in the Main Agent's own history (the candidate
        never sees it), so the next turns know the booked slot itself and not only the SMS's words about it."""
        now = self.booked.get(session_id)
        if now == held:
            return
        notes = [f"released {held}"] if held else []
        notes += [f"booked {now}"] if now else []
        self._get_history(session_id).add_message(
            SystemMessage(content=f"[Calendar: the interview of this candidate was {' and '.join(notes)}.]"))

    def _cancel(self, session_id):
        """The SMS says there will be no interview: the slot the candidate booked goes back to the calendar."""
        previous = self.booked.pop(session_id, None)
        if previous is None:
            return "the SMS says there is no interview; nothing was booked"
        old = datetime.strptime(previous, "%Y-%m-%d %H:%M")
        release_slot(old.date(), old.time())
        return f"the SMS cancels the interview: released {previous}"

    def _what_the_sms_says(self, sms):
        """booked, cancelled or other: what the SMS tells the candidate about the interview (BOOKING_QUESTION)."""
        answer = self.llm.invoke(BOOKING_QUESTION.format(sms=sms)).content.strip().lower()
        return "booked" if answer.startswith("book") else "cancelled" if answer.startswith("cancel") else "other"

    def _ask_scheduling_again(self, session_id):
        """The slot is no longer free, so the Scheduling Advisor now offers the nearest free ones."""
        self.scheduling_advisor.new_turn(session_id)
        self.scheduling_advisor.ask("", session_id=session_id)
        return self.scheduling_advisor.get_last_result(session_id)

    @staticmethod
    def _advice(**results):
        """The Advisors' answers as text for the model."""
        answers = {name: r.model_dump(mode="json") for name, r in results.items() if r is not None}
        if not answers:   # no Advisor was consulted
            return "Write a short SMS that answers the candidate's last message."
        return "Write the SMS to the candidate from these advisors' answers: " + json.dumps(answers)

    def _rewrite(self, session_id, text, facts):
        """The model (without tools) writes this turn's SMS again from `facts`, in the candidate's language, and the
        new SMS replaces the old reply in the conversation history."""
        history = self._get_history(session_id).messages
        earlier = history[:-2] if history and history[-1].type == "ai" else history   # without this turn
        messages = self.prompt.format_messages(history=earlier, input=f"{text}\n\n[{facts}]", agent_scratchpad=[])
        reply = self.llm.invoke(messages).content
        if history and history[-1].type == "ai":
            history[-1] = AIMessage(content=reply)
        return reply
