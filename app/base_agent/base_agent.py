import json
import logging

from langchain_openai import ChatOpenAI
from langchain_classic.agents import create_openai_tools_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import StructuredTool
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from app.consts import DEFAULT_MODEL, REASONING_EFFORT


def chat_model(model=DEFAULT_MODEL, temperature=0, **kwargs):
    """The OpenAI chat model of an agent. API parameters: temperature=0 for focused, repeatable answers;
    reasoning models get reasoning_effort (gpt-6-luna calls tools only with \"none\", see app.consts)."""
    extra = {"reasoning_effort": REASONING_EFFORT[model]} if model in REASONING_EFFORT else {}
    return ChatOpenAI(model=model, temperature=temperature, timeout=60, **extra, **kwargs)


class BaseAgent:
    def __init__(self, tools, system_prompt, model=DEFAULT_MODEL, temperature=0, verbose=False, use_memory=True,
                 llm=None, tool_choice=None, **kwargs):
        self.tools = tools
        self.use_memory = use_memory
        self.llm = llm or chat_model(model, temperature)   # llm: tests pass a fake model
        messages = [("system", system_prompt)]
        if use_memory:
            messages.append(MessagesPlaceholder(variable_name="history"))
        # The tool calls of this turn come AFTER the user message, so the model sees that its question was answered.
        # (With the scratchpad before it, the model saw the question as open and called the same advisor again and again.)
        messages += [("user", "{input}"), MessagesPlaceholder(variable_name="agent_scratchpad")]
        self.prompt = ChatPromptTemplate.from_messages(messages)

        # tool_choice="required": every step of the model is a function call (the agent ends with a return_direct tool)
        llm = self.llm.bind(tool_choice=tool_choice, parallel_tool_calls=False) if tool_choice else self.llm
        agent = create_openai_tools_agent(llm, self.tools, self.prompt)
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
        ) if use_memory else self.executor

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

    def was_consulted(self, session_id):
        """True if this agent answered in the current turn of the session (also when its answer failed: None)."""
        return session_id in self._last_result

    def forget_result(self, session_id):
        """Called by the Main Agent when a new turn starts."""
        self._last_result.pop(session_id, None)

    def consult(self, session_id, compute):
        """The answer of an Advisor to the Main Agent's tool call: computed once per turn, stashed with
        remember_result(), and returned as text. A second call in the same turn gets the same answer back."""
        if self.was_consulted(session_id):
            previous = self.get_last_result(session_id)
            return json.dumps({"note": "This advisor already answered in this turn. Do not consult it again: write the SMS now.",
                               "previous_answer": previous.model_dump(exclude={"sources"}) if previous else None})
        try:
            result = compute()
        except Exception:   # a parse error, a timeout, a model that did not load: the turn goes on without it
            logging.getLogger(__name__).exception("%s gave no answer", type(self).__name__)   # details to the log
            result = None
        self.remember_result(session_id, result)   # stashed too: the Main Agent sees that the advisor failed
        if result is None:
            return json.dumps({"error": "The advisor gave no usable answer"})
        return result.model_dump_json(exclude={"sources"})

    def _get_history(self, session_id):
        if session_id not in self.store:
            self.store[session_id] = ChatMessageHistory()
        return self.store[session_id]

    def ask(self, question: str, session_id: str = "default") -> str:
        config = {"configurable": {"session_id": session_id}}
        return self.runnable.invoke({"input": question}, config=config)["output"]

    def as_tool(self, name: str, description: str, get_session_id=None):
        """Expose this agent as a tool that another agent can call.

        `get_session_id` is a zero-arg callable returning the *caller's*
        current session_id at call time (not a fixed value baked in now) --
        this is how a tool-call, which only exposes `question` to the LLM,
        still ends up scoped to the right candidate's conversation instead
        of every call sharing one "default" memory bucket.
        """
        def run(question: str) -> str:
            session_id = get_session_id() if get_session_id else "default"
            return self.ask(question, session_id=session_id)
        return StructuredTool.from_function(func=run, name=name, description=description)
