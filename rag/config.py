"""Configuration loader backed by environment variables and .env."""

from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _resolve_path(raw_path: str) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


@dataclass(frozen=True)
class Settings:
    """Runtime settings populated strictly from environment variables."""

    llm_provider: str
    embedding_provider: str
    ollama_base_url: str
    ollama_llm_model: str
    ollama_embed_model: str
    openai_api_key: str
    openai_llm_model: str
    openai_embed_model: str
    gemini_api_key: str
    gemini_llm_model: str
    gemini_embed_model: str
    pdf_path: Path
    chroma_persist_dir: Path
    chroma_collection_name: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    min_similarity: float


def load_settings() -> Settings:
    """Load current settings from environment variables."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", "ollama").strip().lower(),
        embedding_provider=os.getenv("EMBEDDING_PROVIDER", "ollama").strip().lower(),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
        ollama_llm_model=os.getenv("OLLAMA_LLM_MODEL", "qwen2.5:7b").strip(),
        ollama_embed_model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text").strip(),
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        openai_llm_model=os.getenv("OPENAI_LLM_MODEL", "gpt-4o-mini").strip(),
        openai_embed_model=os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small").strip(),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_llm_model=os.getenv("GEMINI_LLM_MODEL", "gemini-2.0-flash").strip(),
        gemini_embed_model=os.getenv("GEMINI_EMBED_MODEL", "text-embedding-004").strip(),
        pdf_path=_resolve_path(os.getenv("PDF_PATH", "titancloud_sre_incident_runbook_50p.pdf")),
        chroma_persist_dir=_resolve_path(os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")),
        chroma_collection_name=os.getenv("CHROMA_COLLECTION_NAME", "titancloud_sre_runbook").strip(),
        chunk_size=int(os.getenv("CHUNK_SIZE", "700")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "180")),
        top_k=int(os.getenv("TOP_K", "5")),
        min_similarity=float(os.getenv("MIN_SIMILARITY", "0.25")),
    )
