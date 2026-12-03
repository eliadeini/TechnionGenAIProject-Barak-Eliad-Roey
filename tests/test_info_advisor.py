"""Info Advisor and RAG tests. No API key and no internet.  Run:  python -m pytest -q tests"""
from types import SimpleNamespace

from langchain_core.messages import AIMessage

from app.embedding import embedding
from app.info_advisor.info_advisor import InfoAdvisor
from app.schemas import InfoAdvisorResult
from tests.fakes import FakeLLM

WORDS = ["python", "sql", "javascript", "salary", "django"]


class FakeEmbeddings:
    """Stands in for client.embeddings.create: one dimension per keyword."""

    def create(self, model, input):
        vectors = [[float(w in text.lower()) + 0.01 for w in WORDS] for text in input]
        return SimpleNamespace(data=[SimpleNamespace(embedding=v) for v in vectors])


FAKE_CLIENT = SimpleNamespace(embeddings=FakeEmbeddings())


def test_pdf_is_read_and_split():
    text = embedding.read_pdf_text()
    chunks = embedding.split_text(text)
    assert "Python" in text and len(chunks) > 3
    assert all(len(c) <= 400 for c in chunks)


def test_collection_uses_cosine_and_returns_closest(tmp_path, monkeypatch):
    chunks = ["We use SQL databases", "Strong Python skills", "Salary is discussed in the interview"]
    monkeypatch.setattr(embedding, "split_text", lambda text: chunks)
    collection = embedding.build_collection(client=FAKE_CLIENT, chroma_dir=tmp_path)
    assert collection.configuration_json["hnsw"]["space"] == "cosine"
    assert collection.count() == 3
    embedding.build_collection(client=FAKE_CLIENT, chroma_dir=tmp_path)
    assert collection.count() == 3   # a second build does not add the chunks again
    (best, distance), *_ = embedding.retrieve("Do I need SQL?", k=2, client=FAKE_CLIENT, collection=collection)
    assert best == "We use SQL databases" and 0 <= distance < 0.1


def test_answer_calls_the_search_tool_and_keeps_the_sources():
    llm = FakeLLM(answers=[
        AIMessage(content="", tool_calls=[{"name": "search_job_description", "args": {"query": "SQL"}, "id": "call_1"}]),
        AIMessage(content='{"decision": "info_needed", "found": true, "answer": "SQL is required", '
                          '"next_message": "Yes, SQL is required. Have you used it?"}'),
    ])
    advisor = InfoAdvisor(llm=llm, retriever=lambda q, k: [("We use SQL databases", 0.02)])
    result = advisor.answer([
        {"speaker": "recruiter", "text": "How many years of Python?"},
        {"speaker": "candidate", "text": "Four. Do I need SQL?"},
    ])
    assert isinstance(result, InfoAdvisorResult)
    assert result.decision == "info_needed" and result.found
    assert result.reply_text.startswith("Yes, SQL")
    assert "We use SQL databases" in result.sources[0]
