"""Main Agent.

The Main Agent is a single LLM bound to three tools -- one per Advisor
(Exit, Scheduling, Info). On each turn, the model itself decides whether to
answer directly (for small/basic questions) or call the relevant Advisor
tool, which routes to that Advisor to do the real work.
"""

from base_agent import BaseAgent
from schemas import Action, AgentDecision
from tools.calendar_tools import book_slot

# TODO: from app.config import ...


class MainAgent(BaseAgent):
    """Single LLM + tool-calling agent that consults the Advisors as tools."""

    def __init__(self, exit_advisor, scheduling_advisor, info_advisor):
        self.exit_advisor = exit_advisor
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
                name="schedule_appointment",
                description="Use when the user wants to book an appointment. Pass the full request, "
                            "including any preferred date mentioned anywhere in the conversation.",
                get_session_id=lambda: self.current_session_id,
                get_timestamp=lambda: self.current_timestamp,
            ),
            exit_advisor.as_tool(
                name="decide_whether_to_finish_conversation",
                description="Use every time you need to decide if the conversation with the user should be "
                            "ended, and how to end it.",
                get_session_id=lambda: self.current_session_id,
            ),
        ]
        super().__init__(
            tools=tools,
            system_prompt="You are the main agent of a company's chatbot system. The system was built in order to "
                          "manage recruiting for open jobs at the company."
                          "People that would like to apply to the company, will start a conversation with you."
                          "Your goal is to give them the information they ask, and to schedule an interview. For that "
                          "you will have 3 advisors that will help you:"
                          "1. Info Advisor that will answer the questions that the user asked you and requires data from the"
                          "   company's database (like questions about open positions, or the company in general)."
                          "2. Schedule Advisor that handles the scheduling itself: finds available dates, offers some other"
                          "   possible dates if needed, notifies the interviewer about the date that was set for him."
                          "3. Exist Advisor that will help you decide whether to end the conversation or not.",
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
        # any Advisor.
        intermediate_steps = response.get("intermediate_steps", [])
        consulted_with = intermediate_steps[0][0].tool if intermediate_steps else None

        # The Main Agent's own final completion, after seeing whichever
        # Advisor's answer (if any) came back as the tool observation.
        reply_text = response["output"]

        # consulted_with alone doesn't say what the Advisor actually decided
        # (e.g. Scheduling Advisor consulted while still proposing times vs.
        # just confirming a slot are both "schedule_appointment" calls, but
        # map to different actions) -- so read each Advisor's own stashed
        # structured verdict for this session instead of guessing from the
        # tool name alone. See sms_conversations.json: the confirming turn
        # is labeled "end", not "schedule".
        if consulted_with == "schedule_appointment":
            result = self.scheduling_advisor.get_last_result(session_id)
            if result.confirmed:
                # The candidate just approved a specific slot the Scheduling
                # Advisor proposed. Per the spec, it's the MAIN AGENT that
                # "proceeds to schedule... confirming date and time" -- so
                # this is where the booking actually gets written.
                book_slot(result.confirmed_date, result.confirmed_time)
                action = Action.END
            else:
                action = Action.SCHEDULE
        elif consulted_with == "decide_whether_to_finish_conversation":
            result = self.exit_advisor.get_last_result(session_id)
            action = Action.END if result.should_end else Action.CONTINUE
        else:
            action = Action.CONTINUE

        return AgentDecision(action=action, reply_text=reply_text)
