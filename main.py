"""CLI entrypoint and required answer() export for TitanCloud SRE RAG Assistant."""

import argparse
import json
from typing import Dict, List

from rag.config import load_settings
from rag.pipeline import answer as _pipeline_answer
from rag.vectorstore import ensure_vectorstore

ASSESSMENT_QUESTIONS: List[Dict[str, str]] = [
    {
        "id": "Q1",
        "question": (
            "What exact service-credit percentage is owed to enterprise customers "
            "if monthly cluster uptime falls to 99.2%?"
        ),
    },
    {
        "id": "Q2",
        "question": (
            "When error code ERR_PG_REPLICA_LAG is triggered, what is the maximum "
            "replication-lag threshold, in seconds, before automatic failover begins?"
        ),
    },
    {
        "id": "Q3",
        "question": "What is TitanCloud's current stock ticker price on the NASDAQ exchange?",
    },
    {
        "id": "Q4",
        "question": (
            "How many minutes does the L1 On-Call Engineer have to acknowledge a "
            "Severity-1 (P0) alert before it is escalated to the VP of Infrastructure?"
        ),
    },
    {
        "id": "Q5",
        "question": (
            "What is the approved procedure for replacing a cracked screen on a "
            "company-issued iPhone 15?"
        ),
    },
]


def answer(question: str) -> dict:
    """Returns {"answer": <str>, "sources": [<page_or_chunk_id>, ...]}."""
    return _pipeline_answer(question)


def _provider_label(provider: str, kind: str, settings) -> str:
    models = {
        ("embed", "ollama"): settings.ollama_embed_model,
        ("embed", "openai"): settings.openai_embed_model,
        ("embed", "gemini"): settings.gemini_embed_model,
        ("llm", "ollama"): settings.ollama_llm_model,
        ("llm", "openai"): settings.openai_llm_model,
        ("llm", "gemini"): settings.gemini_llm_model,
    }
    return f"{provider}:{models.get((kind, provider), 'unknown')}"


def run_assessment() -> None:
    """Ingest/reload ChromaDB and run all five assessment questions."""
    settings = load_settings()
    collection, rebuilt = ensure_vectorstore(settings, rebuild=False)
    status = "built & persisted new embeddings" if rebuilt else "reloaded persisted DB (no re-embedding)"
    print("=" * 78)
    print("TitanCloud Enterprise Cloud SRE & Incident Runbook RAG Assistant")
    print("=" * 78)
    print(f"PDF Corpus       : {settings.pdf_path.name}")
    print(f"Vector Store     : ChromaDB ({settings.chroma_persist_dir.name}/)")
    print(f"Collection       : {settings.chroma_collection_name} ({collection.count()} chunks)")
    print(f"Persistence Mode : {status}")
    print(
        f"Providers        : Embed={_provider_label(settings.embedding_provider, 'embed', settings)} | "
        f"LLM={_provider_label(settings.llm_provider, 'llm', settings)}"
    )
    print("=" * 78)

    for item in ASSESSMENT_QUESTIONS:
        result = answer(item["question"])
        print(f"\n[{item['id']}] {item['question']}")
        print(f"Answer  : {result['answer']}")
        print(f"Sources : {result['sources']}")
        print("-" * 78)


def main() -> None:
    parser = argparse.ArgumentParser(description="TitanCloud SRE Incident Runbook RAG CLI")
    parser.add_argument("--ingest", action="store_true", help="Ingest PDF if vector DB is empty")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild ChromaDB embeddings from scratch")
    parser.add_argument("--ask", type=str, help="Ask a single question and print JSON response")
    parser.add_argument("--eval", action="store_true", help="Run all five assessment questions")
    args = parser.parse_args()

    settings = load_settings()
    if args.rebuild or args.ingest:
        collection, rebuilt = ensure_vectorstore(settings, rebuild=args.rebuild)
        action = "Rebuilt" if rebuilt else "Loaded existing"
        print(f"{action} collection '{settings.chroma_collection_name}' with {collection.count()} chunks.")
        if not args.ask and not args.eval:
            return

    if args.ask:
        print(json.dumps(answer(args.ask), indent=2))
        return

    run_assessment()


if __name__ == "__main__":
    main()
