"""Document ingestion and local semantic retrieval helpers."""

import os
import uuid

import chromadb
from chromadb.utils import embedding_functions
from pypdf import PdfReader

CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_store")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "self_healing_rag")
_client = chromadb.PersistentClient(path=CHROMA_DIR)
_embedder = embedding_functions.DefaultEmbeddingFunction()
_collection = _client.get_or_create_collection(
    name=COLLECTION_NAME, embedding_function=_embedder
)


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 160) -> list[str]:
    """Split extracted text into clean overlapping windows."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "chunk_size must be positive and overlap must be smaller than chunk_size"
        )
    normalized = " ".join(text.split())
    chunks = []
    step = chunk_size - overlap
    for start in range(0, len(normalized), step):
        chunk = normalized[start : start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
    return chunks


def ingest_pdf(file_path: str, source_name: str) -> int:
    """Extract, chunk, and index a PDF. Existing copies of the same source are replaced."""
    reader = PdfReader(file_path)
    full_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    chunks = chunk_text(full_text)
    if not chunks:
        return 0

    # Re-uploading a file should update it, not silently create a duplicate corpus.
    existing = _collection.get(where={"source": source_name}, include=[])
    if existing.get("ids"):
        _collection.delete(ids=existing["ids"])

    ids = [str(uuid.uuid4()) for _ in chunks]
    metadata = [{"source": source_name, "chunk_index": i} for i in range(len(chunks))]
    _collection.add(documents=chunks, ids=ids, metadatas=metadata)
    return len(chunks)


def retrieve(query: str, k: int = 4) -> list[dict]:
    """Return top-k chunks with source metadata and distance."""
    if not query.strip() or _collection.count() == 0:
        return []
    results = _collection.query(
        query_texts=[query], n_results=min(k, _collection.count())
    )
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]
    return [
        {"text": doc, "source": meta.get("source", "unknown"), "distance": dist}
        for doc, meta, dist in zip(documents, metadatas, distances)
    ]


def collection_stats() -> dict:
    """Return small, UI-safe inventory stats for the current session."""
    items = _collection.get(include=["metadatas"])
    sources = sorted({m.get("source", "unknown") for m in items.get("metadatas", [])})
    return {"chunks": _collection.count(), "sources": sources}


def collection_is_empty() -> bool:
    return _collection.count() == 0


def reset_collection():
    """Wipe the collection and create a fresh index."""
    global _collection
    _client.delete_collection(COLLECTION_NAME)
    _collection = _client.get_or_create_collection(
        name=COLLECTION_NAME, embedding_function=_embedder
    )
