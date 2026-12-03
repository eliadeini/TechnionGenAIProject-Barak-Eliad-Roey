"""What the three Advisors share, built on the skeleton without changing it.

- settings: the paths and models of the Advisors (app/consts.py keeps only DEFAULT_MODEL).
- skeleton imports: app/base_agent and app/main_agent import `consts`, `base_agent`, `schemas` and `tools` as
  top-level modules, and LangChain 0.3 names (langchain.agents.create_openai_tools_agent, langchain.memory).
  prepare_skeleton_imports() makes those imports work on the course's LangChain 1.2 without editing the files.
- AdvisorAgent: an Advisor is a BaseAgent (as_tool, remember_result, get_last_result come from it), with its own
  model, the prompt order it was measured with, and one answer per turn (consult).
- the result classes extend the classes of app/schemas.py with the fields the Advisors fill.
- ConversationStore: the per-session memory of app/main.py; every Advisor reads the whole conversation from it.
"""
import json
import logging
import os
import sys
import types
from datetime import datetime
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_openai import ChatOpenAI

from app import schemas
from app.consts import DEFAULT_MODEL

try:   # LangChain 1.x moved the classic agents to langchain_classic
    from langchain_classic.agents import AgentExecutor, create_openai_tools_agent
except ImportError:   # LangChain 0.3
    from langchain.agents import AgentExecutor, create_openai_tools_agent

# ---------- settings ----------
ROOT = Path(__file__).resolve().parents[1]
JOB_PDF = ROOT / "data" / "Python Developer Job Description.pdf"
# the vector store is built from the PDF on the first question; it is kept outside the repository
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", Path.home() / ".cache" / "recruiting-chatbot" / "chroma_db"))
EMBEDDING_MODEL = "text-embedding-3-small"
COLLECTION_NAME = "job_description"

BASE_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
# the snapshot of the Hugging Face Hub the adapter was trained on: a later update of the model does not change it
BASE_MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
EXIT_ADAPTER_DIR = ROOT / "models" / "exit_advisor_lora"

# Reasoning models need reasoning_effort="none" to call tools in Chat Completions.
# Models that are not listed get no reasoning_effort (gpt-4o rejects this parameter).
REASONING_EFFORT = {"gpt-6-luna": "none"}

# OPENAI_API_KEY (and TECH_DB_CONNECTION_STRING of app/tools/calendar_tools.py) come from the .env file, never from the code
load_dotenv(ROOT / ".env")


# ---------- the skeleton's imports ----------
def prepare_skeleton_imports():
    """Lets app/base_agent/base_agent.py and app/main_agent/main_agent.py be imported as they are.
    Safe to call more than once; once their imports use app.* and LangChain 1.x names, it is not needed."""
    app_dir = ROOT / "app"
    for path in (app_dir, app_dir / "base_agent"):   # base_agent first: `import base_agent` = base_agent.py
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    import langchain.agents
    for name, value in (("create_openai_tools_agent", create_openai_tools_agent), ("AgentExecutor", AgentExecutor)):
        if not hasattr(langchain.agents, name):
            setattr(langchain.agents, name, value)
    try:
        import langchain.memory  # noqa: F401
    except ImportError:
        from langchain_community.chat_message_histories import ChatMessageHistory
        memory = types.ModuleType("langchain.memory")
        memory.ChatMessageHistory = ChatMessageHistory
        sys.modules["langchain.memory"] = memory


prepare_skeleton_imports()
from app.base_agent.base_agent import BaseAgent  # noqa: E402


def chat_model(model=DEFAULT_MODEL, temperature=0, **kwargs):
    """The OpenAI chat model of an Advisor. API parameters: temperature=0 for focused, repeatable answers;
    reasoning models get reasoning_effort (gpt-6-luna calls tools only with "none")."""
    extra = {"reasoning_effort": REASONING_EFFORT[model]} if model in REASONING_EFFORT else {}
    return ChatOpenAI(model=model, temperature=temperature, timeout=60, **extra, **kwargs)


def check_api_key():
    """A clear message instead of a long error"""
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is missing. Put it in the .env file of the project.")


# ---------- the conversation ----------
def format_history(conversation):
    """sms_conversations.json turns -> 'Recruiter: ...' lines, the input of every Advisor. A string passes as is."""
    if isinstance(conversation, str):
        return conversation
    return "\n".join(f'{t["speaker"].capitalize()}: {t["text"]}' for t in conversation)


def conversation_time(conversation):
    """The time of the last message. The Scheduling Advisor finds "next Friday" from it."""
    return datetime.fromisoformat(conversation[-1]["timestamp_utc"].rstrip("Z"))


class ConversationStore:
    """session_id -> the turns of the conversation (the format of sms_conversations.json), and the booked slot."""

    def __init__(self):
        self.conversations = {}   # session_id -> [{"speaker", "text", "timestamp_utc"}, ...]
        self.booked = {}          # session_id -> "YYYY-MM-DD HH:MM"

    def turns(self, session_id):
        return self.conversations.setdefault(session_id, [])

    def add(self, session_id, speaker, text, time):
        self.turns(session_id).append({"speaker": speaker, "text": text, "timestamp_utc": f"{time:%Y-%m-%dT%H:%M:%S}Z"})


# ---------- the Advisors' agent ----------
class AdvisorAgent(BaseAgent):
    """A BaseAgent for the Advisors.

    BaseAgent.__init__ is not called: it builds a ChatOpenAI client of its own (an Advisor gets its model from
    outside, tests pass a fake one) and puts the tool calls of the turn before the user message. The attributes
    it sets are set here, so every method of BaseAgent works as it is."""

    def __init__(self, tools, system_prompt, model=DEFAULT_MODEL, temperature=0, verbose=False, use_memory=True,
                 llm=None, tool_choice=None, memory=None):
        self.memory = memory   # the ConversationStore of app/main.py; None = the Main Agent's question is the conversation
        self.tools = tools
        self.llm = llm or chat_model(model, temperature)   # llm: tests pass a fake model
        messages = [("system", system_prompt)]
        if use_memory:
            messages.append(MessagesPlaceholder(variable_name="history"))
        # The tool calls of this turn come AFTER the user message, so the model sees that its question was answered.
        # (With the scratchpad before it, the model saw the question as open and called the same tool again and again.)
        messages += [("user", "{input}"), MessagesPlaceholder(variable_name="agent_scratchpad")]
        self.prompt = ChatPromptTemplate.from_messages(messages)

        # tool_choice="required": every step of the model is a function call (the agent ends with a return_direct tool)
        llm = self.llm.bind(tool_choice=tool_choice, parallel_tool_calls=False) if tool_choice else self.llm
        agent = create_openai_tools_agent(llm, self.tools, self.prompt)
        self.executor = AgentExecutor(agent=agent, tools=self.tools, verbose=verbose, return_intermediate_steps=True)
        self.store = {}
        self.runnable = RunnableWithMessageHistory(
            self.executor, get_session_history=self._get_history,
            input_messages_key="input", history_messages_key="history", output_messages_key="output",
        ) if use_memory else self.executor
        self._last_result = {}

    def conversation(self, session_id, question):
        """The whole conversation of the session; without a store, the Main Agent's question stands for it."""
        if self.memory is not None and self.memory.turns(session_id):
            return self.memory.turns(session_id)
        return [{"speaker": "candidate", "text": question, "timestamp_utc": f"{datetime.now():%Y-%m-%dT%H:%M:%S}Z"}]

    def consult(self, session_id, compute):
        """The answer of an Advisor to the Main Agent's tool call: computed once per turn, stashed with
        remember_result(), and returned as text. app/main.py clears it when a new turn starts."""
        if session_id in self._last_result:
            previous = self.get_last_result(session_id)
            return json.dumps({"note": "This advisor already answered in this turn. Do not consult it again: write the SMS now.",
                               "previous_answer": previous.model_dump(mode="json", exclude={"sources"}) if previous else None})
        try:
            result = compute()
        except Exception:   # a parse error, a timeout, a model that did not load: the turn goes on without it
            logging.getLogger(__name__).exception("%s gave no answer", type(self).__name__)   # details to the log
            result = None
        self.remember_result(session_id, result)
        if result is None:
            return json.dumps({"error": "The advisor gave no usable answer"})
        return result.model_dump_json(exclude={"sources"})

    def new_turn(self, session_id):
        """Called by app/main.py before every turn."""
        self._last_result.pop(session_id, None)


# ---------- results ----------
ExitAdvisorResult = schemas.ExitAdvisorResult   # reply_text = the answer of the local model (End / Stay)


class SchedulingAdvisorResult(schemas.SchedulingAdvisorResult):
    """reply_text = the proposed slots as text. confirmed (with confirmed_date and confirmed_time) = the candidate
    agreed to a slot that is free: the Main Agent books it (book_slot of app/tools/calendar_tools.py)."""

    reply_text: str = ""
    confirmed: bool = False
    decision: str = "No answer"          # Sched / Don't Sched. "No answer" = the Advisor failed
    status: Optional[str] = None         # offer, not available, agreed, no free slots / too early, open question, wants to stop
    reason: Optional[str] = None
    proposed_slots: list[str] = []
    question: bool = False               # the candidate's message also asks something: answer it too


class InfoAdvisorResult(schemas.InfoAdvisorResult):
    """reply_text = the suggested next SMS."""

    decision: str = "info_not_needed"   # info_needed / info_not_needed
    found: bool = False                 # the answer was in the retrieved context
    answer: str = ""
    sources: list[str] = []             # the chunks Chroma returned
