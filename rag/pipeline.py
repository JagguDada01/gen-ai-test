"""End-to-end RAG query pipeline exposing answer(question) -> dict."""

from typing import Dict, List, Optional

from rag.config import Settings, load_settings
from rag.llm import generate_grounded_answer
from rag.vectorstore import RetrievedChunk, ensure_vectorstore, query_vectorstore

NOT_FOUND_TEXT = "[not found]"


def _format_source(chunk: RetrievedChunk) -> str:
    return f"Page {chunk.page} ({chunk.chunk_id})"


def _is_not_found(answer_text: str, found_flag: Optional[bool]) -> bool:
    normalized = answer_text.strip().lower().rstrip(".")
    if found_flag is False:
        return True
    if not normalized:
        return True
    return normalized in {"[not found]", "not found", "n/a", "none"} or "[not found]" in normalized


def answer(question: str, settings: Optional[Settings] = None) -> Dict[str, object]:
    """Answer a question strictly from the assigned PDF via ChromaDB RAG.

    Returns {"answer": <str>, "sources": [<page_or_chunk_id>, ...]}.
    If the answer is not in the PDF, returns {"answer": "[not found]", "sources": []}.
    """
    if not question or not question.strip():
        return {"answer": NOT_FOUND_TEXT, "sources": []}

    active_settings = settings or load_settings()
    collection, _ = ensure_vectorstore(active_settings, rebuild=False)
    retrieved = query_vectorstore(collection, question.strip(), active_settings)

    if not retrieved or max(c.similarity for c in retrieved) < active_settings.min_similarity:
        return {"answer": NOT_FOUND_TEXT, "sources": []}

    llm_result = generate_grounded_answer(question.strip(), retrieved, active_settings)
    raw_answer = str(llm_result.get("answer", "")).strip()
    found_flag = llm_result.get("found")

    if _is_not_found(raw_answer, found_flag if isinstance(found_flag, bool) else None):
        return {"answer": NOT_FOUND_TEXT, "sources": []}

    chunk_by_id = {chunk.chunk_id: chunk for chunk in retrieved}
    cited_ids = llm_result.get("cited_chunk_ids") or []
    sources: List[str] = []
    seen = set()

    for cid in cited_ids:
        if isinstance(cid, str) and cid in chunk_by_id and cid not in seen:
            sources.append(_format_source(chunk_by_id[cid]))
            seen.add(cid)

    if not sources:
        # Fallback to top retrieved chunk if the model omitted cited_chunk_ids.
        sources.append(_format_source(retrieved[0]))

    return {"answer": raw_answer, "sources": sources}
