"""The embedding step: the job description PDF is split into chunks by LangChain's text splitter and stored in
Chroma, which embeds them with OpenAI (OpenAIEmbeddings). Every chunk has the code of its job (metadata "job"), so a
search covers the conversation's job. The app runs it when it starts (app.main.warm_up), and it can run alone from the
project root (it updates the folder):
    python -m app.embedding.embedding
The Info Advisor only searches the stored collection (retrieve in app/info_advisor/info_advisor.py)."""
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from PyPDF2 import PdfReader

from app.jobs import DEFAULT_CODE

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")   # OPENAI_API_KEY

JOB_PDF = ROOT / "data" / "Python Developer Job Description.pdf"   # the course's job description, of DEFAULT_CODE
# the start of the chunk ids -> (the file, the code of its job). The course's PDF is the only source: a store built
# with the job and company pages of the tests loses their chunks on the next build
SOURCES = {"chunk": (JOB_PDF, DEFAULT_CODE)}
# outside the repository
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", Path.home() / ".cache" / "recruiting-chatbot" / "chroma_db"))
EMBEDDING_MODEL = "text-embedding-3-small"
COLLECTION_NAME = "position_and_company"   # the name of the first version, which also had a company page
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
    """id -> (text, metadata) of every chunk: chunk_0, chunk_1... of the job description PDF. metadata: {"job": the
    job's code}"""
    texts = {prefix: (read_pdf_text() if path.suffix == ".pdf" else path.read_text(encoding="utf-8"), code)
             for prefix, (path, code) in SOURCES.items()}
    return {f"{prefix}_{i}": (chunk, {"job": code}) for prefix, (text, code) in texts.items()
            for i, chunk in enumerate(SPLITTER.split_text(text))}


def build_store(chroma_dir=CHROMA_DIR, embeddings=None):
    """The job description in Chroma, as the files are now. Only what changed is embedded: a chunk that is no longer
    in the files (or was changed, also in its job) is deleted, and a new or changed chunk is added, so a start with
    nothing changed makes no OpenAI call. Before, a folder that had chunks was never updated, so it kept what an
    earlier run put there."""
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


if __name__ == "__main__":
    store = build_store()
    print(f"{len(store.get()['ids'])} chunks of the job description PDF in {CHROMA_DIR}")
