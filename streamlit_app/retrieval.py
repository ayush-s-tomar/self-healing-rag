"""Document ingestion and session-isolated semantic retrieval helpers."""

import hashlib
import logging
import os
import uuid
from collections.abc import Iterable

import chromadb
from chromadb.utils import embedding_functions
from pypdf import PdfReader

CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_store")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "self_healing_rag")
_client = chromadb.PersistentClient(path=CHROMA_DIR)
_embedder = embedding_functions.DefaultEmbeddingFunction()
_collection = None
_active_collection_name = None
_logger = logging.getLogger(__name__)


def session_collection_name(session_id: str) -> str:
    """Return a Chroma-safe, non-identifying collection name for a session."""
    digest = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:20]
    return f"{COLLECTION_NAME}_{digest}"


def configure_collection(name: str) -> None:
    """Switch the active index. The UI calls this once per Streamlit session."""
    global _collection, _active_collection_name
    if not name or not name.replace("_", "").isalnum():
        raise ValueError(
            "Collection name must contain only letters, numbers, and underscores"
        )
    if name != _active_collection_name:
        _collection = _client.get_or_create_collection(
            name=name, embedding_function=_embedder
        )
        _active_collection_name = name


def _get_collection():
    if _collection is None:
        configure_collection(COLLECTION_NAME)
    return _collection


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 160) -> list[str]:
    """Split extracted text into clean overlapping windows."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "chunk_size must be positive and overlap must be smaller than chunk_size"
        )
    normalized = " ".join(text.split())
    step = chunk_size - overlap
    return [
        normalized[start : start + chunk_size].strip()
        for start in range(0, len(normalized), step)
        if normalized[start : start + chunk_size].strip()
    ]


def chunk_pages(
    pages: Iterable[str], chunk_size: int = 900, overlap: int = 160
) -> list[dict]:
    """Chunk pages independently so every result can cite its PDF page."""
    output = []
    for page_number, page_text in enumerate(pages, start=1):
        for chunk_index, text in enumerate(chunk_text(page_text, chunk_size, overlap)):
            output.append(
                {"text": text, "page": page_number, "page_chunk_index": chunk_index}
            )
    return output


def ingest_pdf(file_path: str, source_name: str) -> int:
    """Extract and index a PDF while preserving page-level citation metadata."""
    collection = _get_collection()
    reader = PdfReader(file_path)
    chunks = chunk_pages(page.extract_text() or "" for page in reader.pages)
    if not chunks:
        return 0

    existing = collection.get(where={"source": source_name}, include=[])
    if existing.get("ids"):
        collection.delete(ids=existing["ids"])

    ids = [str(uuid.uuid4()) for _ in chunks]
    metadata = [
        {
            "source": source_name,
            "page": chunk["page"],
            "chunk_index": i,
            "page_chunk_index": chunk["page_chunk_index"],
        }
        for i, chunk in enumerate(chunks)
    ]
    collection.add(
        documents=[chunk["text"] for chunk in chunks], ids=ids, metadatas=metadata
    )
    return len(chunks)


def retrieve(query: str, k: int = 4) -> list[dict]:
    """Return top-k chunks with source metadata and distance."""
    collection = _get_collection()
    count = collection.count()
    if not query.strip() or count == 0:
        return []
    results = collection.query(query_texts=[query], n_results=min(k, count))
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]
    seen = set()
    output = []
    for doc, meta, dist in zip(documents, metadatas, distances):
        key = (meta.get("source"), meta.get("page"), doc[:160])
        if key in seen:
            continue
        seen.add(key)
        output.append(
            {
                "text": doc,
                "source": meta.get("source", "unknown"),
                "page": meta.get("page"),
                "distance": dist,
                "relevance": round(max(0.0, 1.0 - float(dist) / 2.0), 3),
            }
        )
    return output


def collection_stats() -> dict:
    """Return UI-safe inventory stats for the active session index."""
    collection = _get_collection()
    items = collection.get(include=["metadatas"])
    sources = sorted({m.get("source", "unknown") for m in items.get("metadatas", [])})
    return {
        "chunks": collection.count(),
        "sources": sources,
        "collection": _active_collection_name,
    }


def collection_is_empty() -> bool:
    return _get_collection().count() == 0


def reset_collection() -> None:
    """Wipe only the active session collection and recreate it."""
    global _collection
    collection = _get_collection()
    _client.delete_collection(collection.name)
    _collection = _client.get_or_create_collection(
        name=collection.name, embedding_function=_embedder
    )


def cleanup_collection(name: str) -> None:
    """Best-effort cleanup hook for hosts that track abandoned sessions."""
    if name and name != _active_collection_name:
        try:
            _client.delete_collection(name)
        except Exception:
            _logger.debug(
                "Could not clean up abandoned collection %s", name, exc_info=True
            )
