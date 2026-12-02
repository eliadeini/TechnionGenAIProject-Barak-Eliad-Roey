from langchain_openai import ChatOpenAI
from langchain.agents import create_openai_tools_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import StructuredTool
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain.memory import ChatMessageHistory
from consts import DEFAULT_MODEL

class BaseAgent:
    def __init__(self, tools, system_prompt, model=DEFAULT_MODEL, temperature=0, verbose=False, **kwargs):
        self.tools = tools
        self.llm = ChatOpenAI(model=model, temperature=temperature)
        messages = [("system", system_prompt)]
        messages.append(MessagesPlaceholder(variable_name="history"))
        messages += [MessagesPlaceholder(variable_name="agent_scratchpad"), ("user", "{input}")]
        self.prompt = ChatPromptTemplate.from_messages(messages)

        agent = create_openai_tools_agent(self.llm, self.tools, self.prompt)
        self.executor = AgentExecutor(agent=agent, tools=self.tools, verbose=verbose)
        self.store = {}
        self.runnable = RunnableWithMessageHistory(
            self.executor,
            get_session_history=self._get_history,
            input_messages_key="input",
            history_messages_key="history",
        )

    def _get_history(self, session_id):
        if session_id not in self.store:
            self.store[session_id] = ChatMessageHistory()
        return self.store[session_id]

    def ask(self, question: str, session_id: str = "default") -> str:
        config = {"configurable": {"session_id": session_id}} if self.use_memory else {}
        return self.runnable.invoke({"input": question}, config=config)["output"]

    def as_tool(self, name: str, description: str):
        """Expose this agent as a tool that another agent can call."""
        def run(question: str) -> str:
            return self.ask(question)
        return StructuredTool.from_function(func=run, name=name, description=description)