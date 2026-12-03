"""Job description -> embeddings -> Chroma, as in the Embedding & Retrieval lesson.

documents -> embeddings -> Chroma -> query embedding -> retrieve top docs -> context for the LLM.
Build once:  python -m app.embedding.embedding
"""
import chromadb
from openai import OpenAI
from PyPDF2 import PdfReader

from app.consts import CHROMA_DIR, COLLECTION_NAME, EMBEDDING_MODEL, JOB_PDF


def read_pdf_text(pdf_path=JOB_PDF):
    reader = PdfReader(str(pdf_path))
    pages = [page.extract_text() or "" for page in reader.pages]
    lines = [line.strip() for page in pages for line in page.splitlines()]
    return "\n".join(line for line in lines if line)


def split_text(text, chunk_size=400, overlap=80):
    """Chunks of up to chunk_size characters that end between words; each one repeats about overlap characters."""
    words, chunks, current = text.split(), [], []
    for word in words:
        if current and len(" ".join(current + [word])) > chunk_size:
            chunks.append(" ".join(current))
            while current and len(" ".join(current)) > overlap:
                current.pop(0)
        current.append(word)
    if current:
        chunks.append(" ".join(current))
    return chunks


def embed(texts, client=None):
    client = client or OpenAI()
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    return [item.embedding for item in response.data]


def get_collection(chroma_dir=CHROMA_DIR):
    chroma_client = chromadb.PersistentClient(path=str(chroma_dir))
    # Chroma's default space is l2; the lesson compares embeddings with cosine distance.
    return chroma_client.get_or_create_collection(name=COLLECTION_NAME, configuration={"hnsw": {"space": "cosine"}})


def build_collection(client=None, chroma_dir=CHROMA_DIR):
    collection = get_collection(chroma_dir)
    if collection.count():
        return collection
    documents = split_text(read_pdf_text())
    collection.add(
        documents=documents,
        embeddings=embed(documents, client),
        ids=[f"chunk_{i}" for i in range(len(documents))],
    )
    return collection


def retrieve(question, k=3, client=None, collection=None):
    """Embed the question with the SAME model and return the k closest chunks."""
    collection = collection or build_collection(client)
    results = collection.query(query_embeddings=embed([question], client), n_results=k)
    return list(zip(results["documents"][0], results["distances"][0]))


if __name__ == "__main__":
    collection = build_collection()
    print("chunks:", collection.count())
    for doc, distance in retrieve("Which databases should I know?", k=2, collection=collection):
        print(f"{distance:.3f}", doc[:120].replace("\n", " "))
