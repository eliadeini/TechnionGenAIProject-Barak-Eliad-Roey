"""Main Agent.

The Main Agent is a single LLM bound to three tools -- one per Advisor
(Exit, Scheduling, Info). On each turn, the model itself decides whether to
answer directly (for small/basic questions) or call the relevant Advisor
tool, which routes to that Advisor to do the real work.
"""
import json
from datetime import datetime

from langchain_core.messages import AIMessage

from app.base_agent.base_agent import BaseAgent
from app.schemas import Action, AgentDecision
from app.tools.calendar_tools import book_slot, release_slot

SCHEDULING_TOOL = "schedule_appointment"
EXIT_TOOL = "decide_whether_to_finish_conversation"

# What AgentExecutor returns when the model keeps calling tools until max_iterations. It must never reach the candidate.
STOPPED = "Agent stopped"

SYSTEM_PROMPT = """You are the main agent of a company's chatbot system, built to manage recruiting for open jobs at the company.
People who would like to apply start a conversation with you by SMS. Your goal is to give them the information they ask for, and to schedule an interview.
You have 3 advisors:
1. Info Advisor: answers the candidate's questions that need data about the company or the open position.
2. Scheduling Advisor: gives scheduling information: the free interview times, and whether a time the candidate wants is free.
3. Exit Advisor: helps you decide whether to end the conversation.
Consult each advisor at most once per message, then write one short SMS to the candidate.
Offer only interview times that the Scheduling Advisor returned.
Say that a time is taken, or that no time is free, only when the Scheduling Advisor's status is "not available" or "no free slots".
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
        # current candidate's session; the timestamp lets the Scheduling Advisor read "next Friday".
        self.current_session_id = None
        self.current_timestamp = None

        tools = [
            info_advisor.as_tool(
                name="ask_knowledge_base",
                description="Use for any question about the company or the open position. Pass the candidate's "
                            "question and its context.",
                get_session_id=lambda: self.current_session_id,
            ),
            scheduling_advisor.as_tool(
                name=SCHEDULING_TOOL,
                description="Use to get scheduling information: the free interview times, or whether a time the "
                            "candidate asked for, suggested or accepted is free.",
                get_session_id=lambda: self.current_session_id,
                get_timestamp=lambda: self.current_timestamp,
            ),
            exit_advisor.as_tool(
                name=EXIT_TOOL,
                description="Use to decide whether the conversation with the candidate should end.",
                get_session_id=lambda: self.current_session_id,
            ),
        ]
        super().__init__(tools=tools, system_prompt=SYSTEM_PROMPT)

    def handle_turn(self, session_id, text, timestamp):
        """One turn for `session_id`: the model answers, consulting the Advisors it needs; the action is decided from
        every Advisor it consulted (not only the first), and an agreed slot is booked here, by the Main Agent.
        `timestamp` is when `text` was sent (a datetime)."""
        self.current_session_id = session_id
        self.current_timestamp = timestamp
        response = self.runnable.invoke({"input": text}, config={"configurable": {"session_id": session_id}})

        consulted = [action.tool for action, _ in response.get("intermediate_steps", [])]
        reply_text = response["output"]
        # each Advisor stashes its structured verdict for this session (None if it failed)
        scheduling = self.scheduling_advisor.get_last_result(session_id) if SCHEDULING_TOOL in consulted else None
        exit_verdict = self.exit_advisor.get_last_result(session_id) if EXIT_TOOL in consulted else None

        action, note = Action.CONTINUE, None
        if scheduling is not None and scheduling.confirmed:
            booked, note = self._book(session_id, scheduling)
            if booked:
                action = Action.END
            else:   # taken by someone else since the Advisor checked it: offer the nearest free times instead
                scheduling = self._ask_scheduling_again(session_id)
                action = Action.SCHEDULE if scheduling is not None and scheduling.proposed_slots else Action.CONTINUE
                reply_text = self._rewrite(session_id, text, "The time the candidate chose was just taken by someone "
                                           "else. " + self._advice(scheduling=scheduling))
        elif scheduling is not None and scheduling.proposed_slots:
            action = Action.SCHEDULE   # times were offered (sms_conversations.json labels this turn "schedule")
        elif scheduling is not None and scheduling.status == "not qualified":
            action = Action.END   # no Python code of their own after two questions: the SMS declines politely
        elif exit_verdict is not None and exit_verdict.should_end:
            action = Action.END

        if reply_text.startswith(STOPPED):   # the model kept calling tools: write the SMS from what they answered
            reply_text = self._rewrite(session_id, text, self._advice(scheduling=scheduling, exit=exit_verdict))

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
        slot = f"{result.confirmed_date} {result.confirmed_time:%H:%M}"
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

    def _ask_scheduling_again(self, session_id):
        """The slot is no longer free, so the Scheduling Advisor now offers the nearest free ones."""
        self.scheduling_advisor.new_turn(session_id)
        self.scheduling_advisor.ask("", session_id=session_id)
        return self.scheduling_advisor.get_last_result(session_id)

    @staticmethod
    def _advice(**results):
        """The Advisors' answers as text for the model."""
        answers = {name: r.model_dump(mode="json") for name, r in results.items() if r is not None}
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
