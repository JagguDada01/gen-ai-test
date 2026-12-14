"""Persistent ChromaDB vector store management."""

from dataclasses import dataclass
from typing import List, Tuple

import chromadb
from chromadb.api.models.Collection import Collection

from rag.config import Settings
from rag.embeddings import generate_embeddings
from rag.ingest import load_and_chunk_pdf


@dataclass(frozen=True)
class RetrievedChunk:
    """Chunk returned by vector similarity search."""

    chunk_id: str
    text: str
    page: int
    source: str
    distance: float
    similarity: float


def _get_client(settings: Settings) -> chromadb.PersistentClient:
    settings.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(settings.chroma_persist_dir))


def ensure_vectorstore(
    settings: Settings,
    rebuild: bool = False,
) -> Tuple[Collection, bool]:
    """Load persisted ChromaDB collection or ingest & embed the PDF if empty.

    Returns (collection, was_rebuilt). When was_rebuilt is False, existing
    persisted embeddings are reused without regenerating them.
    """
    client = _get_client(settings)

    if rebuild:
        try:
            client.delete_collection(name=settings.chroma_collection_name)
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=settings.chroma_collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    if collection.count() > 0 and not rebuild:
        return collection, False

    chunks = load_and_chunk_pdf(
        pdf_path=settings.pdf_path,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    if not chunks:
        raise RuntimeError(f"No text chunks extracted from {settings.pdf_path}")

    texts = [c.text for c in chunks]
    embeddings = generate_embeddings(texts, settings)

    collection.upsert(
        ids=[c.chunk_id for c in chunks],
        documents=texts,
        embeddings=embeddings,
        metadatas=[
            {
                "page": c.page,
                "chunk_index": c.chunk_index,
                "chunk_id": c.chunk_id,
                "source": c.source,
            }
            for c in chunks
        ],
    )
    return collection, True


def query_vectorstore(
    collection: Collection,
    question: str,
    settings: Settings,
) -> List[RetrievedChunk]:
    """Retrieve the top-k most similar chunks from ChromaDB for a question."""
    query_embedding = generate_embeddings([question], settings)[0]
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=settings.top_k,
        include=["documents", "metadatas", "distances"],
    )

    ids = results.get("ids", [[]])[0]
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    retrieved: List[RetrievedChunk] = []
    for cid, doc, meta, dist in zip(ids, docs, metas, distances):
        distance = float(dist)
        retrieved.append(
            RetrievedChunk(
                chunk_id=cid,
                text=doc,
                page=int(meta["page"]),
                source=str(meta.get("source", settings.pdf_path.name)),
                distance=distance,
                similarity=1.0 - distance,
            )
        )
    return retrieved
