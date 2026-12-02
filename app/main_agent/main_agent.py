"""Main Agent.

The Main Agent is a single LLM bound to three tools -- one per Advisor
(Exit, Scheduling, Info). On each turn, the model itself decides whether to
answer directly (for small/basic questions) or call the relevant Advisor
tool, which routes to that Advisor to do the real work.
"""

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain.agents import create_openai_tools_agent, AgentExecutor
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from base_agent import BaseAgent

# TODO: from app.config import ...


class MainAgent(BaseAgent):
    """Single LLM + tool-calling agent that consults the Advisors as tools."""

    def __init__(self, exit_advisor, scheduling_advisor, info_advisor):
        tools = [
            info_advisor.as_tool(
                name="ask_knowledge_base",
                description="Use for any question about the company: services, policies, job descriptions. "
                            "Pass the user's question and its context (history), so the Info Advisor will "
                            "give a full and correct answer.",
            ),
            scheduling_advisor.as_tool(
                name="schedule_appointment",
                description="Use when the user wants to book an appointment. Pass the full request, "
                            "including any preferred date mentioned anywhere in the conversation.",
            ),
            exit_advisor.as_tool(
                name="decide_whether_to_finish_conversation",
                description="Use every time you need to decide if the conversation with the user should be" \
                            "ended, and how to end it.",
            )
        ]
        super().__init__(
            tools=tools,
            system_prompt="You are the main agent of a company's chatbot system. The system was built in order to " \
                          "manage recruiting for open jobs at the company."
                          "People that would like to apply to the company, will start a conversation with you."
                          "Your goal is to give them the information they ask, and to schedule an interview. For that "
                          "you will have 3 advisors that will help you:"
                          "1. Info Advisor that will answer the questions that the user asked you and requires data from the"
                          "   company's database (like questions about open positions, or the company in general)."
                          "2. Schedule Advisor that handles the scheduling itself: finds available dates, offers some other"
                          "   possible dates if needed, notifies the interviewer about the date that was set for him."
                          "3. Exist Advisor that will help you decide whether to end the conversation or not.",
            **kwargs
        )
    
    def _build_tools(self):
        """Wrap each Advisor as a tool the main LLM can call directly.

        Each tool is a thin proxy to the matching Advisor's method -- the
        LLM decides whether/when to call it; the Advisor does the real work.

        TODO: an Advisor's method currently expects the full `conversation`,
        but a tool call only gives you the LLM-extracted argument below
        (e.g. `question`, `preferred_time`, `reason`). Decide how to get the
        actual conversation history in here too (e.g. close over
        self._get_history(session_id), or have handle_turn pass session_id
        through some other way).
        """


        @tool("info_advisor")
        def info_advisor_tool(question: str) -> str:
            """Consult the Info Advisor to answer a candidate question about the position.
               The Info Advisors will fetch data about the company or about certain jobs from a Data Base,
               using """
            return self.info_advisor.answer(question).reply_text

        @tool("scheduling_advisor")
        def scheduling_advisor_tool(preferred_time: str) -> str:
            """Consult the Scheduling Advisor to propose/validate interview slots."""
            return self.scheduling_advisor.propose_slots(preferred_time).reply_text

        @tool("exit_advisor")
        def exit_advisor_tool(reason: str) -> str:
            """Consult the Exit Advisor to confirm whether ending the conversation is appropriate."""
            return self.exit_advisor.evaluate(reason).reply_text

        return [info_advisor_tool, scheduling_advisor_tool, exit_advisor_tool]

    def _get_history(self, session_id):
        if session_id not in self._history_store:
            self._history_store[session_id] = ChatMessageHistory()
        return self._history_store[session_id]

    def handle_turn(self, session_id, text):
        """Handle one turn of the conversation for `session_id`.

        TODO:
        - Call self.executor_with_memory.invoke(...) for this session_id.
        - The model answers directly (no tool call) for small/basic
          questions, or calls the matching Advisor tool otherwise.
        - Read `consulted_with` (SCHEDULING / INFO / EXIT / None) back out
          of the model's output to derive the final Action -- this is what
          keeps evaluation against sms_conversations.json clean even though
          an LLM, not fixed Python logic, is choosing the routing.
        - Package the result into the final AgentDecision (action,
          reply_text, reasoning) and return it.
        """
        raise NotImplementedError
