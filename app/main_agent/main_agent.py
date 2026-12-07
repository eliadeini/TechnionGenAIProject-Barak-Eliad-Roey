"""Main Agent.

The Main Agent is a single LLM bound to three tools -- one per Advisor
(Exit, Scheduling, Info). On each turn, the model itself decides whether to
answer directly (for small/basic questions) or call the relevant Advisor
tool, which routes to that Advisor to do the real work.
"""

from datetime import datetime

from app.base_agent.base_agent import BaseAgent
from app.schemas import Action, AgentDecision
from app.tools.calendar_tools import book_slot, release_slot

SCHEDULING_TOOL = "schedule_appointment"
EXIT_TOOL = "decide_whether_to_finish_conversation"

# What AgentExecutor returns when the model keeps calling tools until max_iterations. It must never reach the candidate.
STOPPED = "Agent stopped"


class MainAgent(BaseAgent):
    """Single LLM + tool-calling agent that consults the Advisors as tools."""

    def __init__(self, exit_advisor, scheduling_advisor, info_advisor, booked=None):
        """`booked`: session_id -> the slot that candidate booked ("YYYY-MM-DD HH:MM"). app/main.py passes the dict
        of its conversation store, which the Scheduling Advisor also reads, so a booked slot stays the candidate's."""
        self.exit_advisor = exit_advisor
        self.booked = booked if booked is not None else {}
        self.scheduling_advisor = scheduling_advisor
        self.info_advisor = info_advisor

        # Set per-turn in handle_turn; read by the tool closures below so
        # each Advisor call is scoped to the current candidate's session
        # (both for memory and for get_last_result), instead of every call
        # sharing one "default" bucket.
        self.current_session_id = None

        # Set per-turn in handle_turn; only the Scheduling Advisor's tool
        # reads this -- it's the one that needs to infer relative dates
        # ("next Friday") from the time the conversation took place.
        self.current_timestamp = None

        tools = [
            info_advisor.as_tool(
                name="ask_knowledge_base",
                description="Use for any question about the company: services, policies, job descriptions. "
                            "Pass the user's question and its context (history), so the Info Advisor will "
                            "give a full and correct answer.",
                get_session_id=lambda: self.current_session_id,
            ),
            scheduling_advisor.as_tool(
                name=SCHEDULING_TOOL,
                description="Use when the candidate described their Python experience, or talks about an interview "
                            "or its time (asks, suggests, accepts or turns down a time). Pass the full request, "
                            "including any preferred date mentioned anywhere in the conversation. Offer the "
                            "candidate only the times it returns.",
                get_session_id=lambda: self.current_session_id,
                get_timestamp=lambda: self.current_timestamp,
            ),
            exit_advisor.as_tool(
                name=EXIT_TOOL,
                description="Use every time you need to decide if the conversation with the user should be "
                            "ended, and how to end it.",
                get_session_id=lambda: self.current_session_id,
            ),
        ]
        super().__init__(
            tools=tools,
            system_prompt="You are the main agent of a company's chatbot system. The system was built in order to "
                          "manage recruiting for open jobs at the company. "
                          "People that would like to apply to the company will start a conversation with you by SMS. "
                          "Your goal is to give them the information they ask, and to schedule an interview. For that "
                          "you have 3 advisors that will help you:\n"
                          "1. Info Advisor, that answers the questions the candidate asked you that require data "
                          "about the company (like questions about open positions, or the company in general).\n"
                          "2. Scheduling Advisor, that handles the scheduling itself: finds available dates, and "
                          "offers other possible dates if needed.\n"
                          "3. Exit Advisor, that helps you decide whether to end the conversation or not.\n"
                          "Consult each advisor at most once per message, then write one short SMS to the candidate.",
        )

    def handle_turn(self, session_id, text, timestamp):
        """Handle one turn of the conversation for `session_id`. It handles only conversations that started
        by the user, and not responses of other agents.

        `timestamp` is when `text` was sent (a datetime) -- e.g. from
        Streamlit's "now" for live use, or a turn's timestamp_utc when
        replaying sms_conversations.json for evaluation. Needed so the
        Scheduling Advisor can infer relative dates ("next Friday") from
        when the conversation actually took place, not real wall-clock time.
        """
        # Make the current session_id/timestamp available to the
        # Advisor-tool closures built in __init__ -- neither can be a direct
        # tool argument, since that's not something the LLM should be
        # filling in itself.
        self.current_session_id = session_id
        self.current_timestamp = timestamp

        # Send the candidate's message to the LLM. It decides itself,
        # based on self.prompt + the bound tools, whether to answer directly
        # or call one of the three Advisor tools (info/scheduling/exit).
        response = self.runnable.invoke(
            {"input": text},
            config={"configurable": {"session_id": session_id}},
        )

        # `intermediate_steps` is a list of (AgentAction, observation) tuples,
        # one per tool call the agent made before its final answer. Empty
        # means the LLM answered the candidate directly, without consulting
        # any Advisor. The action is decided from ALL the Advisors consulted in
        # this turn, not only the first one: the model often asks the Exit
        # Advisor first and the Scheduling Advisor second.
        intermediate_steps = response.get("intermediate_steps", [])
        consulted = [action.tool for action, _ in intermediate_steps]

        # The Main Agent's own final completion, after seeing the Advisors' answers.
        reply_text = response["output"]

        # Each Advisor stashes its structured verdict for this session (None if it failed).
        scheduling = self.scheduling_advisor.get_last_result(session_id) if SCHEDULING_TOOL in consulted else None
        exit_verdict = self.exit_advisor.get_last_result(session_id) if EXIT_TOOL in consulted else None

        action, note = Action.CONTINUE, None
        if scheduling is not None and scheduling.confirmed:
            # The candidate approved a specific free slot. Per the spec, it's the MAIN AGENT that
            # "proceeds to schedule... confirming date and time" -- so this is where the booking is written.
            booked_now, note = self._book(session_id, scheduling)
            if booked_now:
                action = Action.END
            else:
                # Taken by someone else since the Advisor checked it: offer the nearest free times instead.
                reply_text, action = self._slot_taken_reply(session_id), Action.SCHEDULE
        elif scheduling is not None and scheduling.proposed_slots:
            action = Action.SCHEDULE   # times were offered (sms_conversations.json labels this turn "schedule")
        elif exit_verdict is not None and exit_verdict.should_end:
            action = Action.END

        if reply_text.startswith(STOPPED):   # the model kept calling tools: never send LangChain's message
            reply_text = self._fallback_reply(scheduling, action)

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

    def _slot_taken_reply(self, session_id):
        """The agreed slot was taken by someone else: ask the Scheduling Advisor again (the slot is no longer free,
        so it offers the nearest ones)."""
        self.scheduling_advisor.new_turn(session_id)
        self.scheduling_advisor.ask("", session_id=session_id)
        result = self.scheduling_advisor.get_last_result(session_id)
        if result is not None and result.proposed_slots:
            return f"Sorry, that time was just taken. Could you do {result.reply_text}?"
        return "Sorry, that time was just taken. A recruiter will get back to you with other times."

    @staticmethod
    def _fallback_reply(scheduling, action):
        if action == Action.END and scheduling is not None and scheduling.confirmed:
            return f"Great, you're booked for {scheduling.reply_text}. See you then!"
        if action == Action.SCHEDULE and scheduling is not None:
            return f"Could you meet on {scheduling.reply_text}?"
        return "Thanks for your message! Could you tell me a bit more?"
