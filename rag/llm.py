"""Grounded LLM generation supporting local Ollama, OpenAI, and Gemini."""

import json
import re
from typing import Any, Dict, List
import requests

from rag.config import Settings
from rag.vectorstore import RetrievedChunk

SYSTEM_PROMPT = """You are a strict, evidence-grounded Enterprise SRE Assistant for TitanCloud.
Answer the user's question using ONLY the explicitly provided context excerpts from the runbook PDF.

Strict Rules:
1. Do NOT use external knowledge, assumptions, or general facts not explicitly written in the provided context.
2. If the provided context does NOT explicitly contain the answer to the question, respond with:
   {"found": false, "answer": "[not found]", "cited_chunk_ids": []}
3. If the provided context DOES contain the answer, respond with:
   {"found": true, "answer": "<concise, complete answer grounded strictly in the context, including all relevant thresholds or steps stated>", "cited_chunk_ids": ["<chunk_id>", ...]}
4. Include ONLY the chunk_id(s) whose text directly supports your answer.
5. Do not extrapolate or guess missing details. Output valid JSON only."""


def _build_user_prompt(question: str, chunks: List[RetrievedChunk]) -> str:
    context_blocks = []
    for chunk in chunks:
        context_blocks.append(
            f"[chunk_id: {chunk.chunk_id} | page: {chunk.page}]\n{chunk.text}"
        )
    context_str = "\n\n---\n\n".join(context_blocks)
    return (
        f"CONTEXT EXCERPTS:\n{context_str}\n\n"
        f"QUESTION: {question}\n\n"
        "Respond with JSON only:"
    )


def _chat_ollama(system_prompt: str, user_prompt: str, settings: Settings) -> str:
    response = requests.post(
        f"{settings.ollama_base_url}/api/chat",
        json={
            "model": settings.ollama_llm_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "format": "json",
            "stream": False,
            "options": {"temperature": 0.0},
        },
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["message"]["content"]


def _chat_openai(system_prompt: str, user_prompt: str, settings: Settings) -> str:
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY must be set when LLM_PROVIDER=openai")
    response = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {settings.openai_api_key}"},
        json={
            "model": settings.openai_llm_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.0,
        },
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def _chat_gemini(system_prompt: str, user_prompt: str, settings: Settings) -> str:
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY must be set when LLM_PROVIDER=gemini")
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{settings.gemini_llm_model}:generateContent"
    )
    response = requests.post(
        url,
        params={"key": settings.gemini_api_key},
        json={
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
            },
        },
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["candidates"][0]["content"]["parts"][0]["text"]


_LLM_CLIENTS = {
    "ollama": _chat_ollama,
    "openai": _chat_openai,
    "gemini": _chat_gemini,
}


def _parse_json_response(raw_text: str) -> Dict[str, Any]:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
    if "[not found]" in cleaned.lower():
        return {"found": False, "answer": "[not found]", "cited_chunk_ids": []}
    return {"found": True, "answer": cleaned, "cited_chunk_ids": []}


def generate_grounded_answer(
    question: str,
    chunks: List[RetrievedChunk],
    settings: Settings,
) -> Dict[str, Any]:
    """Generate a strictly grounded answer and extract cited chunk IDs."""
    chat_fn = _LLM_CLIENTS.get(settings.llm_provider)
    if chat_fn is None:
        raise ValueError(f"Unsupported LLM_PROVIDER: {settings.llm_provider}")

    user_prompt = _build_user_prompt(question, chunks)
    raw = chat_fn(SYSTEM_PROMPT, user_prompt, settings)
    return _parse_json_response(raw)
