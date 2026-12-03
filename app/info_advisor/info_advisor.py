"""Conversation Info Advisor.

Helps answer the candidate's questions about the position, formulates the
next message, and maintains engagement -- while steering the conversation
toward the end goal of scheduling an interview. Answers come from the job
description through RAG: Chroma returns the closest chunks, and the model
answers based only on them (Embedding & Retrieval lesson).
"""
from pathlib import Path

from langchain_core.output_parsers import JsonOutputParser
from langchain_core.tools import tool

from app.base_agent.base_agent import BaseAgent
from app.embedding.embedding import retrieve
from app.memory import format_history
from app.schemas import InfoAdvisorResult

PROMPT_FILE = Path(__file__).with_name("info_advisor.txt")


def make_search_tool(retriever=retrieve, k=3):

    @tool
    def search_job_description(query: str) -> str:
        """Search the Python Developer job description and return the most relevant passages."""
        chunks = retriever(query, k=k)
        return "<sources>\n" + "\n".join(f'<source distance="{d:.3f}">{doc}</source>' for doc, d in chunks) + "\n</sources>"

    return search_job_description


class InfoAdvisor(BaseAgent):
    """Answers candidate questions and drafts the next reply."""

    def __init__(self, llm=None, retriever=retrieve, verbose=False, memory=None):
        self.memory = memory   # the ConversationStore of the system (app.memory); the Main Agent shares its own
        super().__init__(
            tools=[make_search_tool(retriever)],
            system_prompt=PROMPT_FILE.read_text(encoding="utf-8"),
            use_memory=False,   # every call gets the whole conversation
            llm=llm,
            verbose=verbose,
        )

    def ask(self, question, session_id="default"):
        """The Main Agent's tool call (as_tool): answers from the complete conversation of the session."""
        return self.consult(session_id, lambda: self.answer(self.memory.turns(session_id)))

    def answer(self, conversation) -> InfoAdvisorResult:
        """Draft a reply to the candidate's latest message."""
        result = self.executor.invoke({"input": format_history(conversation)})
        advice = JsonOutputParser().parse(result["output"])
        return InfoAdvisorResult(
            reply_text=advice.get("next_message", ""),
            decision=advice.get("decision", "info_not_needed"),
            found=bool(advice.get("found", False)),
            answer=advice.get("answer", ""),
            sources=[str(observation) for _, observation in result["intermediate_steps"]],
        )
