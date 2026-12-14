"""Embedding generation supporting local Ollama, OpenAI, and Gemini."""

from typing import List
import requests

from rag.config import Settings


def _embed_ollama(texts: List[str], settings: Settings) -> List[List[float]]:
    """Generate embeddings using a local Ollama server."""
    url = f"{settings.ollama_base_url}/api/embed"
    response = requests.post(
        url,
        json={"model": settings.ollama_embed_model, "input": texts},
        timeout=120,
    )
    if response.status_code == 404:
        # Fallback for older Ollama versions exposing /api/embeddings only.
        vectors: List[List[float]] = []
        for text in texts:
            single = requests.post(
                f"{settings.ollama_base_url}/api/embeddings",
                json={"model": settings.ollama_embed_model, "prompt": text},
                timeout=120,
            )
            single.raise_for_status()
            vectors.append(single.json()["embedding"])
        return vectors

    response.raise_for_status()
    return response.json()["embeddings"]


def _embed_openai(texts: List[str], settings: Settings) -> List[List[float]]:
    """Generate embeddings using the OpenAI Embeddings API."""
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY must be set when EMBEDDING_PROVIDER=openai")
    response = requests.post(
        "https://api.openai.com/v1/embeddings",
        headers={"Authorization": f"Bearer {settings.openai_api_key}"},
        json={"model": settings.openai_embed_model, "input": texts},
        timeout=60,
    )
    response.raise_for_status()
    data = sorted(response.json()["data"], key=lambda item: item["index"])
    return [item["embedding"] for item in data]


def _embed_gemini(texts: List[str], settings: Settings) -> List[List[float]]:
    """Generate embeddings using the Gemini API."""
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY must be set when EMBEDDING_PROVIDER=gemini")
    model = settings.gemini_embed_model
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:batchEmbedContents"
    payload = {
        "requests": [
            {
                "model": f"models/{model}",
                "content": {"parts": [{"text": text}]},
            }
            for text in texts
        ]
    }
    response = requests.post(
        url,
        params={"key": settings.gemini_api_key},
        json=payload,
        timeout=60,
    )
    response.raise_for_status()
    return [item["values"] for item in response.json()["embeddings"]]


_EMBEDDERS = {
    "ollama": _embed_ollama,
    "openai": _embed_openai,
    "gemini": _embed_gemini,
}


def generate_embeddings(
    texts: List[str],
    settings: Settings,
    batch_size: int = 32,
) -> List[List[float]]:
    """Generate dense vector embeddings for a list of strings in batches."""
    if not texts:
        return []
    embed_fn = _EMBEDDERS.get(settings.embedding_provider)
    if embed_fn is None:
        raise ValueError(f"Unsupported EMBEDDING_PROVIDER: {settings.embedding_provider}")

    vectors: List[List[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        vectors.extend(embed_fn(batch, settings))
    return vectors
