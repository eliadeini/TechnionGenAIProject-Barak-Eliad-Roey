"""What the three Advisors share: the OpenAI model, the agent class (a BaseAgent) and the conversation as text.
Importing it loads .env and makes app/base_agent and app/main_agent importable as they are."""
import json
import logging
import sys
import types
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from langchain_classic.agents import AgentExecutor, create_openai_tools_agent
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

from app.consts import DEFAULT_MODEL

ROOT = Path(__file__).resolve().parents[1]

# gpt-6-luna calls tools in Chat Completions only with reasoning_effort="none"; gpt-4o rejects the parameter
REASONING_EFFORT = {"gpt-6-luna": "none"}

load_dotenv(ROOT / ".env")   # OPENAI_API_KEY and TECH_DB_CONNECTION_STRING stay out of the code


def prepare_skeleton_imports():
    """base_agent.py and main_agent.py import top-level modules (consts, base_agent, schemas, tools) and LangChain
    0.3 names; this makes those imports work on LangChain 1.2 without editing the files. Safe to call twice."""
    app_dir = ROOT / "app"
    for path in (app_dir, app_dir / "base_agent"):   # base_agent ends first: `import base_agent` = base_agent.py
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    import langchain.agents
    langchain.agents.create_openai_tools_agent = create_openai_tools_agent
    langchain.agents.AgentExecutor = AgentExecutor
    memory = types.ModuleType("langchain.memory")
    memory.ChatMessageHistory = InMemoryChatMessageHistory
    sys.modules["langchain.memory"] = memory


prepare_skeleton_imports()
from app.base_agent.base_agent import BaseAgent  # noqa: E402


def chat_model(**kwargs):
    """The OpenAI model of the Advisors; temperature=0 for focused, repeatable answers."""
    return ChatOpenAI(model=DEFAULT_MODEL, temperature=0, timeout=60,
                      reasoning_effort=REASONING_EFFORT.get(DEFAULT_MODEL), **kwargs)


def format_history(conversation):
    """sms_conversations.json turns -> 'Recruiter: ...' lines, the input of every Advisor."""
    return "\n".join(f'{t["speaker"].capitalize()}: {t["text"]}' for t in conversation)


class AdvisorAgent(BaseAgent):
    """BaseAgent.__init__ is not called: it builds a ChatOpenAI of its own, without reasoning_effort and timeout (an
    Advisor gets chat_model() or a model from outside, tests pass a fake one) and puts the tool calls of the turn
    before the user message. The attributes it sets are set here, so every method of BaseAgent works as it is."""

    def __init__(self, tools, system_prompt, verbose=False, llm=None, tool_choice=None, memory=None):
        self.memory = memory   # the ConversationStore of app/main.py; None = the Main Agent's question is the conversation
        self.tools = tools
        self.llm = llm or chat_model()
        # no history placeholder: every call gets the whole conversation as its input (format_history).
        # The tool calls of this turn after the user message: placed before it, the model saw its question as still
        # open and called the same tool again and again
        self.prompt = ChatPromptTemplate.from_messages(
            [("system", system_prompt), ("user", "{input}"), MessagesPlaceholder(variable_name="agent_scratchpad")])

        # tool_choice="required": every step of the model is a function call (the agent ends with a return_direct tool)
        llm = self.llm.bind(tool_choice=tool_choice, parallel_tool_calls=False) if tool_choice else self.llm
        agent = create_openai_tools_agent(llm, self.tools, self.prompt)
        self.executor = AgentExecutor(agent=agent, tools=self.tools, verbose=verbose)
        self.store = {}   # only BaseAgent._get_history reads it
        self.runnable = self.executor
        self._last_result = {}

    def conversation(self, session_id, question):
        """The whole conversation of the session; without a store, the Main Agent's question stands for it."""
        if self.memory is not None and self.memory.turns(session_id):
            return self.memory.turns(session_id)
        # local time, like ConversationStore.add; the Z keeps the format of sms_conversations.json
        return [{"speaker": "candidate", "text": question, "timestamp_utc": f"{datetime.now():%Y-%m-%dT%H:%M:%S}Z"}]

    def consult(self, session_id, compute):
        """The Advisor's answer to the Main Agent's tool call, as text: computed once per turn and kept with
        remember_result() until new_turn()."""
        if session_id in self._last_result:
            previous = self.get_last_result(session_id)
            return json.dumps({"note": "This advisor already answered in this turn. Do not consult it again: write the SMS now.",
                               "previous_answer": previous.model_dump(mode="json") if previous else None})
        try:
            result = compute()
        except Exception:   # a parse error, a timeout, a model that did not load: the turn goes on without it
            logging.getLogger(__name__).exception("%s gave no answer", type(self).__name__)
            result = None
        self.remember_result(session_id, result)
        if result is None:
            return json.dumps({"error": "The advisor gave no usable answer"})
        return result.model_dump_json()

    def new_turn(self, session_id):
        """Called by app/main.py before every turn."""
        self._last_result.pop(session_id, None)
