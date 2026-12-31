"""Provider-agnostic RAG answer generator with grounded citations and zero-key fallback."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

import httpx

from .config import Config

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class RAGResponse:
    question: str
    answer: str
    provider: str
    sources: list[dict[str, Any]]


def _format_context(hits: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for idx, hit in enumerate(hits, start=1):
        p = hit.get("payload") or {}
        lines.append(
            f"[{idx}] file={p.get('file_name')} region={p.get('bbox_id')} "
            f"(score={hit.get('score')}):\n{p.get('text', '')}"
        )
    return "\n\n".join(lines)


def _extractive_fallback(question: str, hits: list[dict[str, Any]]) -> str:
    """Build a concise, strictly grounded answer directly from retrieved chunks."""
    if not hits:
        return "No indexed slide chunks matched your question yet. Sync a slide or document first."

    q_words = {w for w in re.findall(r"[a-z0-9]+", question.lower()) if len(w) > 2}
    best_sentences: list[tuple[int, float, str, str]] = []

    for hit in hits[:4]:
        p = hit.get("payload") or {}
        text = str(p.get("text") or "").strip()
        if not text:
            continue
        cite = f"[{p.get('file_name')} · {p.get('bbox_id')}]"
        parts = re.split(r"(?<=[.!?])\s+", text) or [text]
        for sent in parts:
            s = sent.strip()
            if not s:
                continue
            s_words = set(re.findall(r"[a-z0-9]+", s.lower()))
            overlap = len(q_words & s_words)
            best_sentences.append((overlap, float(hit.get("score") or 0.0), s, cite))

    best_sentences.sort(key=lambda item: (item[0], item[1]), reverse=True)
    top = best_sentences[:3]
    if not top:
        p = hits[0].get("payload") or {}
        return f"{p.get('text', '')} [{p.get('file_name')} · {p.get('bbox_id')}]"

    summary = "\n".join(f"- {sent} {cite}" for _, _, sent, cite in top)
    return f"Based on the latest indexed slide chunks:\n{summary}"


def _ask_gemini(question: str, context: str, config: Config) -> str:
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{config.gemini_model}:generateContent?key={config.gemini_api_key}"
    )
    prompt = (
        "Answer the user's question strictly using the provided slide chunks. "
        "Cite the exact file name and region ID inline. Be concise.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    resp = httpx.post(
        url,
        json={"contents": [{"parts": [{"text": prompt}]}]},
        timeout=30.0,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["candidates"][0]["content"]["parts"][0]["text"].strip()


def _ask_openai(question: str, context: str, config: Config) -> str:
    resp = httpx.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {config.openai_api_key}"},
        json={
            "model": config.openai_model,
            "temperature": 0.1,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Answer strictly using the provided slide chunks. "
                        "Cite file name and region ID inline. Be concise."
                    ),
                },
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
            ],
        },
        timeout=30.0,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"].strip()


def _ask_ollama(question: str, context: str, config: Config) -> str:
    prompt = (
        "Answer strictly using the provided slide chunks. Cite file name and region ID inline. Be concise.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    resp = httpx.post(
        f"{config.ollama_url.rstrip('/')}/api/generate",
        json={"model": config.ollama_model, "prompt": prompt, "stream": False},
        timeout=45.0,
    )
    resp.raise_for_status()
    return str(resp.json().get("response", "")).strip()


def generate_rag_answer(question: str, hits: list[dict[str, Any]], config: Config) -> RAGResponse:
    """Generate a grounded answer using Gemini, OpenAI, Ollama, or extractive fallback."""
    context = _format_context(hits)
    pref = config.llm_provider

    attempts: list[tuple[str, Any]] = []
    if pref == "gemini" or (pref == "auto" and config.gemini_api_key):
        attempts.append((f"gemini:{config.gemini_model}", lambda: _ask_gemini(question, context, config)))
    if pref == "openai" or (pref == "auto" and config.openai_api_key):
        attempts.append((f"openai:{config.openai_model}", lambda: _ask_openai(question, context, config)))
    if pref == "ollama":
        attempts.append((f"ollama:{config.ollama_model}", lambda: _ask_ollama(question, context, config)))

    if hits:
        for provider_name, fn in attempts:
            try:
                answer = fn()
                if answer:
                    return RAGResponse(question=question, answer=answer, provider=provider_name, sources=hits)
            except Exception as exc:
                logger.warning("RAG provider %s failed (%s); trying fallback.", provider_name, exc)

    answer = _extractive_fallback(question, hits)
    return RAGResponse(question=question, answer=answer, provider="extractive-local", sources=hits)
