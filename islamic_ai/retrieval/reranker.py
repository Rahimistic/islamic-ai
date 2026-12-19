"""Pluggable local cross-encoder rerankers (100% offline)."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

import httpx

from islamic_ai.models import EvidenceItem
from islamic_ai.text.normalize import normalize_for_search


class RerankerProvider(ABC):
    """Reranks candidate EvidenceItems against a query."""

    @abstractmethod
    def rerank(self, query: str, candidates: list[EvidenceItem], top_k: int = 3) -> list[EvidenceItem]: ...


class NoOpReranker(RerankerProvider):
    """Pass-through reranker used automatically when neural embeddings are active (preserves RRF ranking)."""

    def rerank(self, query: str, candidates: list[EvidenceItem], top_k: int = 3) -> list[EvidenceItem]:
        return candidates[:top_k]


_RERANK_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "what", "does", "about", "into", "according", "explain", "detailed", "is", "in", "of", "to", "or",
    "في", "من", "على", "عن", "إلى", "الى", "ما", "هل", "هذا", "هذه",
    "کا", "کی", "کے", "میں", "سے", "کو", "پر", "ہے", "ہیں", "کیا", "اور",
}


class LexicalOverlapReranker(RerankerProvider):
    """Deterministic fallback reranker combining prior relevance score with content-word overlap."""

    def rerank(self, query: str, candidates: list[EvidenceItem], top_k: int = 8) -> list[EvidenceItem]:
        q_tokens = {
            t for t in re.findall(r"[\w\u0600-\u06FF]+", normalize_for_search(query))
            if len(t) >= 2 and t not in _RERANK_STOPWORDS
        }
        scored: list[tuple[float, EvidenceItem]] = []
        for item in candidates:
            doc_text = f"{item.arabic_text} {item.translation_text} {item.reference_label} {item.madhhab_tag}"
            d_tokens = {
                t for t in re.findall(r"[\w\u0600-\u06FF]+", normalize_for_search(doc_text))
                if len(t) >= 2 and t not in _RERANK_STOPWORDS
            }
            overlap = (len(q_tokens & d_tokens) / max(len(q_tokens), 1)) if q_tokens else 0.0
            exact_bonus = 0.50 if item.retrieval_channel == "exact" else 0.0
            final_score = round(0.30 * item.retrieval_score + 0.70 * overlap + exact_bonus, 4)
            updated = item.model_copy(update={"retrieval_score": final_score})
            scored.append((final_score, updated))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in scored[:top_k]]


class LlamaCppRerankerProvider(RerankerProvider):
    """Calls a local loopback llama-server (--reranking) running BGE-Reranker-v2-M3 or Qwen3-Reranker."""

    def __init__(self, base_url: str = "http://127.0.0.1:8083", timeout: float = 60.0) -> None:
        if not (base_url.startswith("http://127.0.0.1") or base_url.startswith("http://localhost")):
            raise ValueError("Offline policy violation: reranker server must bind to loopback only.")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def rerank(self, query: str, candidates: list[EvidenceItem], top_k: int = 8) -> list[EvidenceItem]:
        if not candidates:
            return []
        docs = [f"{c.reference_label}\n{c.arabic_text}\n{c.translation_text}".strip() for c in candidates]
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(
                f"{self.base_url}/v1/rerank",
                json={"query": query, "documents": docs, "top_n": min(top_k, len(docs))},
            )
            resp.raise_for_status()
            payload = resp.json()
        reranked: list[EvidenceItem] = []
        for entry in payload.get("results", []):
            idx = int(entry["index"])
            score = float(entry["relevance_score"])
            reranked.append(candidates[idx].model_copy(update={"retrieval_score": score}))
        return reranked[:top_k]
