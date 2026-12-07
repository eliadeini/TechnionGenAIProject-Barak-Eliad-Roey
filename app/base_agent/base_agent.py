from langchain_classic.agents import AgentExecutor, create_openai_tools_agent   # LangChain 1.x: the classic agents
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI

from app.consts import DEFAULT_MODEL, REASONING_EFFORT

class BaseAgent:
    def __init__(self, tools, system_prompt, model=DEFAULT_MODEL, temperature=0, verbose=False, **kwargs):
        self.tools = tools
        # reasoning_effort=None (a model not in REASONING_EFFORT) sends no such parameter
        self.llm = ChatOpenAI(model=model, temperature=temperature, timeout=60,
                              reasoning_effort=REASONING_EFFORT.get(model))
        messages = [("system", system_prompt)]
        messages.append(MessagesPlaceholder(variable_name="history"))
        # The tool calls of this turn come AFTER the user message: with the scratchpad first, the model saw the
        # question as still open and called the same tool again until "Agent stopped due to max iterations."
        messages += [("user", "{input}"), MessagesPlaceholder(variable_name="agent_scratchpad")]
        self.prompt = ChatPromptTemplate.from_messages(messages)

        agent = create_openai_tools_agent(self.llm, self.tools, self.prompt)
        self.executor = AgentExecutor(
            agent=agent, tools=self.tools, verbose=verbose, return_intermediate_steps=True
        )
        self.store = {}
        self.runnable = RunnableWithMessageHistory(
            self.executor,
            get_session_history=self._get_history,
            input_messages_key="input",
            history_messages_key="history",
            output_messages_key="output",
        )

        # Keyed by session_id. A tool's observation (what as_tool() returns
        # to the caller's tool-calling loop) can only be a plain string, so
        # when an Advisor's own answer is a structured AdvisorResult, it
        # stashes the full object here via remember_result() -- the caller
        # (MainAgent.handle_turn) reads it back via get_last_result() once it
        # knows which Advisor (if any) was consulted.
        self._last_result = {}

    def remember_result(self, session_id, result):
        self._last_result[session_id] = result

    def get_last_result(self, session_id):
        return self._last_result.get(session_id)

    def _get_history(self, session_id):
        if session_id not in self.store:
            self.store[session_id] = InMemoryChatMessageHistory()
        return self.store[session_id]

    def ask(self, question: str, session_id: str = "default") -> str:
        config = {"configurable": {"session_id": session_id}}
        return self.runnable.invoke({"input": question}, config=config)["output"]

    def as_tool(self, name: str, description: str, get_session_id=None, get_timestamp=None):
        """Expose this agent as a tool that another agent can call.

        `get_session_id` is a zero-arg callable returning the *caller's*
        current session_id at call time (not a fixed value baked in now) --
        this is how a tool-call, which only exposes `question` to the LLM,
        still ends up scoped to the right candidate's conversation instead
        of every call sharing one "default" memory bucket.

        `get_timestamp` is a zero-arg callable returning the current
        message's timestamp -- only meaningful for the Scheduling Advisor,
        which needs to infer relative dates ("next Friday") from the time
        the conversation took place, per the spec. Folded into the question
        text itself, since a tool's exposed argument schema can't include
        anything beyond what the LLM is meant to fill in.
        """
        def run(question: str) -> str:
            session_id = get_session_id() if get_session_id else "default"
            if get_timestamp:
                question = f"[Message timestamp: {get_timestamp().isoformat()}] {question}"
            return self.ask(question, session_id=session_id)
        return StructuredTool.from_function(func=run, name=name, description=description)