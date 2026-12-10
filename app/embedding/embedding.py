"""The offline embedding step, separate from the chatbot: the job description PDF, the page of every job (data/jobs)
and the company page are split into chunks by LangChain's text splitter and stored in Chroma, which embeds them with
OpenAI (OpenAIEmbeddings). Every chunk has the code of its job (metadata "job"; "" for the company page), so a search
covers one job and the company. Run it from the project root before the app, and again after a change to those files
(it updates the folder):
    python -m app.embedding.embedding
The Info Advisor only searches the stored collection (retrieve in app/info_advisor/info_advisor.py)."""
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from PyPDF2 import PdfReader

from app.jobs import DEFAULT_CODE, JOBS

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")   # OPENAI_API_KEY

JOB_PDF = ROOT / "data" / "Python Developer Job Description.pdf"   # the course's job description, of DEFAULT_CODE
# The PDF says little about the company itself: "tell me about the company" got "I don't have details" (bug report,
# conversations 4 and 5)
COMPANY_PAGE = ROOT / "data" / "company" / "company.md"
# the start of the chunk ids -> (the file, the code of its job). "chunk" and "company": the ids of the first version
SOURCES = {"chunk": (JOB_PDF, DEFAULT_CODE), "company": (COMPANY_PAGE, ""),
           **{f"job {code}": (job.file, code) for code, job in JOBS.items()}}
# outside the repository
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", Path.home() / ".cache" / "recruiting-chatbot" / "chroma_db"))
EMBEDDING_MODEL = "text-embedding-3-small"
COLLECTION_NAME = "position_and_company"   # the job descriptions and the company page
SPLITTER = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=80)


def read_pdf_text():
    pages = [page.extract_text() for page in PdfReader(JOB_PDF).pages]
    lines = [line.strip() for page in pages for line in page.splitlines()]
    return "\n".join(line for line in lines if line)


def open_store(chroma_dir=CHROMA_DIR, embeddings=None):
    """The collection in Chroma. The chunks here and the question in the Info Advisor are embedded by the same
    OpenAIEmbeddings model; tests pass fake embeddings."""
    # Chroma's default space is l2; the lesson compares embeddings with cosine distance
    return Chroma(collection_name=COLLECTION_NAME, persist_directory=str(chroma_dir),
                  embedding_function=embeddings or OpenAIEmbeddings(model=EMBEDDING_MODEL),
                  collection_configuration={"hnsw": {"space": "cosine"}})


def chunks():
    """id -> (text, metadata) of every chunk: chunk_0, chunk_1... of the job description PDF, company_0... of the
    company page, "job Sql Dev_0"... of each job's page. metadata: {"job": the job's code, "" for the company page}"""
    texts = {prefix: (read_pdf_text() if path.suffix == ".pdf" else path.read_text(encoding="utf-8"), code)
             for prefix, (path, code) in SOURCES.items()}
    return {f"{prefix}_{i}": (chunk, {"job": code}) for prefix, (text, code) in texts.items()
            for i, chunk in enumerate(SPLITTER.split_text(text))}


def build_store(chroma_dir=CHROMA_DIR, embeddings=None):
    """The job descriptions and the company page in Chroma, as the files are now. Only what changed is embedded: a
    chunk that is no longer in the files (or was changed, also in its job) is deleted, and a new or changed chunk is
    added. Before, a folder that had chunks was never updated, so it kept what an earlier run put there."""
    store = open_store(chroma_dir, embeddings)
    wanted = chunks()
    stored = store.get(include=["documents", "metadatas"])
    have = {i: (text, meta or {}) for i, text, meta in zip(stored["ids"], stored["documents"], stored["metadatas"])}
    old = [i for i, chunk in have.items() if wanted.get(i) != chunk]
    if old:
        store.delete(ids=old)
    new = [i for i, chunk in wanted.items() if have.get(i) != chunk]
    if new:
        store.add_texts([wanted[i][0] for i in new], metadatas=[wanted[i][1] for i in new], ids=new)
    return store


def build_store_if_empty(chroma_dir=None, embeddings=None):
    """On a new server, where nobody ran this step (Streamlit Community Cloud), the app's first start builds the
    collection (app.main.warm_up). A collection that has chunks stays as it is: run this file to update it."""
    chroma_dir = chroma_dir or CHROMA_DIR
    if not open_store(chroma_dir, embeddings).get(limit=1)["ids"]:
        build_store(chroma_dir, embeddings)


if __name__ == "__main__":
    store = build_store()
    print(f"{len(store.get()['ids'])} chunks of the job description PDF, {len(JOBS)} job pages and the company page "
          f"in {CHROMA_DIR}")
