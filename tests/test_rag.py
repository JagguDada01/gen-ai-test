"""Tests for PDF ingestion, ChromaDB persistence, and grounded RAG answers."""

from dataclasses import replace
from pathlib import Path

from main import ASSESSMENT_QUESTIONS, answer
from rag.config import load_settings
from rag.ingest import chunk_text, load_and_chunk_pdf
from rag.vectorstore import ensure_vectorstore


def test_chunk_text_overlap_and_bounds():
    text = "Paragraph one is here.\n\n" + ("word " * 120) + "\n\nFinal paragraph."
    chunks = chunk_text(text, chunk_size=200, chunk_overlap=50)
    assert len(chunks) > 2
    assert all(len(c) <= 220 for c in chunks)
    # Adjacent chunks share overlapping words.
    tail_words = set(chunks[0].split()[-5:])
    head_words = set(chunks[1].split()[:15])
    assert tail_words & head_words


def test_pdf_ingestion_covers_all_50_pages():
    settings = load_settings()
    chunks = load_and_chunk_pdf(
        settings.pdf_path,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    pages = {c.page for c in chunks}
    assert len(pages) == 50
    assert min(pages) == 1 and max(pages) == 50


def test_chromadb_persistence_reloads_without_reembedding(tmp_path: Path, monkeypatch):
    base_settings = load_settings()
    test_settings = replace(
        base_settings,
        chroma_persist_dir=tmp_path / "chroma_test",
        chroma_collection_name="test_persistence_col",
    )

    embed_calls = {"count": 0}

    def fake_embeddings(texts, settings, batch_size=32):
        embed_calls["count"] += 1
        return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

    monkeypatch.setattr("rag.vectorstore.generate_embeddings", fake_embeddings)

    col1, rebuilt1 = ensure_vectorstore(test_settings, rebuild=False)
    assert rebuilt1 is True
    assert col1.count() > 0
    assert embed_calls["count"] == 1

    # Second load must reuse persisted ChromaDB without calling generate_embeddings again.
    col2, rebuilt2 = ensure_vectorstore(test_settings, rebuild=False)
    assert rebuilt2 is False
    assert col2.count() == col1.count()
    assert embed_calls["count"] == 1


def test_answer_handles_empty_input():
    res = answer("   ")
    assert res == {"answer": "[not found]", "sources": []}


def test_assessment_questions_q1_to_q5():
    results = {item["id"]: answer(item["question"]) for item in ASSESSMENT_QUESTIONS}

    for qid, res in results.items():
        assert isinstance(res, dict), f"{qid} must return a dict"
        assert isinstance(res.get("answer"), str), f"{qid} answer must be str"
        assert isinstance(res.get("sources"), list), f"{qid} sources must be list"

    # Q1: 25% service credit on Page 9
    assert "25%" in results["Q1"]["answer"]
    assert any("Page 9" in s for s in results["Q1"]["sources"])

    # Q2: 45 seconds on Page 22
    assert "45" in results["Q2"]["answer"]
    assert any("Page 22" in s for s in results["Q2"]["sources"])

    # Q3: Not in PDF -> exact [not found]
    assert results["Q3"]["answer"] == "[not found]"
    assert results["Q3"]["sources"] == []

    # Q4: 15 minutes total (and/or 5 min L1) on Page 41
    assert "15" in results["Q4"]["answer"]
    assert any("Page 41" in s for s in results["Q4"]["sources"])

    # Q5: Not in PDF -> exact [not found]
    assert results["Q5"]["answer"] == "[not found]"
    assert results["Q5"]["sources"] == []
