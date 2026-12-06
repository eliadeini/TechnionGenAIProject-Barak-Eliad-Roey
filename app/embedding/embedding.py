"""The offline embedding step, separate from the chatbot: the job description PDF is split into chunks, embedded with
OpenAI and stored in Chroma. Run it once from the project root, before the app:
    python -m app.embedding.embedding
The Info Advisor only searches the stored collection (retrieve in app/info_advisor/info_advisor.py)."""
import os
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from openai import OpenAI
from PyPDF2 import PdfReader

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")   # OPENAI_API_KEY

JOB_PDF = ROOT / "data" / "Python Developer Job Description.pdf"
# outside the repository
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", Path.home() / ".cache" / "recruiting-chatbot" / "chroma_db"))
EMBEDDING_MODEL = "text-embedding-3-small"
COLLECTION_NAME = "job_description"


def read_pdf_text():
    pages = [page.extract_text() for page in PdfReader(JOB_PDF).pages]
    lines = [line.strip() for page in pages for line in page.splitlines()]
    return "\n".join(line for line in lines if line)


def split_text(text, chunk_size=400, overlap=80):
    """Chunks of at most chunk_size characters, cut between words. Each chunk starts with the last words of the
    previous one, at most overlap characters."""
    chunks, current = [], []
    for word in text.split():
        if current and len(" ".join(current + [word])) > chunk_size:
            chunks.append(" ".join(current))
            while current and len(" ".join(current)) > overlap:
                current.pop(0)
        current.append(word)
    if current:
        chunks.append(" ".join(current))
    return chunks


def embed(texts, client=None):
    """The chunks here, and the question in the Info Advisor, are embedded with the same model."""
    response = (client or OpenAI()).embeddings.create(model=EMBEDDING_MODEL, input=texts)
    return [item.embedding for item in response.data]


def open_collection(chroma_dir=CHROMA_DIR):
    # Chroma's default space is l2; the lesson compares embeddings with cosine distance
    chroma = chromadb.PersistentClient(path=str(chroma_dir))
    return chroma.get_or_create_collection(name=COLLECTION_NAME, configuration={"hnsw": {"space": "cosine"}})


def build_collection(client=None, chroma_dir=CHROMA_DIR):
    """The job description in Chroma. Embeds the chunks only when the collection is empty: the folder keeps them."""
    collection = open_collection(chroma_dir)
    if not collection.count():
        documents = split_text(read_pdf_text())
        collection.add(documents=documents, embeddings=embed(documents, client),
                       ids=[f"chunk_{i}" for i in range(len(documents))])
    return collection


if __name__ == "__main__":
    print(f"{build_collection().count()} chunks of {JOB_PDF.name} in {CHROMA_DIR}")
