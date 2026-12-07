"""The offline embedding step, separate from the chatbot: the job description PDF is split into chunks by LangChain's
text splitter and stored in Chroma, which embeds them with OpenAI (OpenAIEmbeddings). Run it once from the project
root, before the app:
    python -m app.embedding.embedding
The Info Advisor only searches the stored collection (retrieve in app/info_advisor/info_advisor.py)."""
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from PyPDF2 import PdfReader

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")   # OPENAI_API_KEY

JOB_PDF = ROOT / "data" / "Python Developer Job Description.pdf"
# outside the repository
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", Path.home() / ".cache" / "recruiting-chatbot" / "chroma_db"))
EMBEDDING_MODEL = "text-embedding-3-small"
COLLECTION_NAME = "position_and_company"   # the job description; documents about the company can be added to it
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


def build_store(chroma_dir=CHROMA_DIR, embeddings=None):
    """The job description in Chroma. Adds the chunks only when the collection is empty: the folder keeps them."""
    store = open_store(chroma_dir, embeddings)
    if not store.get(limit=1)["ids"]:
        chunks = SPLITTER.split_text(read_pdf_text())
        store.add_texts(chunks, ids=[f"chunk_{i}" for i in range(len(chunks))])
    return store


if __name__ == "__main__":
    print(f"{len(build_store().get()['ids'])} chunks of {JOB_PDF.name} in {CHROMA_DIR}")
