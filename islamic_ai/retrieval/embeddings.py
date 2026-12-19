"""Pluggable local embedding providers (100% offline, loopback IPC only)."""

from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod

import httpx
import numpy as np


class EmbeddingProvider(ABC):
    """Abstract interface allowing embedding models to be swapped without changing retrieval logic."""

    @property
    @abstractmethod
    def dimension(self) -> int: ...

    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalized float32 embeddings of shape (len(texts), dimension)."""


class HashEmbeddingProvider(EmbeddingProvider):
    """Deterministic zero-dependency local embedder for unit tests and offline smoke runs."""

    def __init__(self, dim: int = 256) -> None:
        self._dim = dim

    @property
    def dimension(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = re.findall(r"[\w\u0600-\u06FF]+", text.lower())
            # Combine word tokens and character trigrams for cross-variant robustness
            features: list[str] = list(tokens)
            for tok in tokens:
                if len(tok) >= 3:
                    features.extend(tok[i : i + 3] for i in range(len(tok) - 2))
            for feat in features:
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                val = int.from_bytes(digest, "little")
                idx = val % self._dim
                sign = 1.0 if (val & 1) == 0 else -1.0
                out[row_idx, idx] += sign
            norm = float(np.linalg.norm(out[row_idx]))
            if norm > 0:
                out[row_idx] /= norm
        return out


class LlamaCppEmbeddingProvider(EmbeddingProvider):
    """Calls a local loopback llama-server (--embedding) running BGE-M3 or Qwen3-Embedding GGUF."""

    def __init__(self, base_url: str = "http://127.0.0.1:8082", dim: int = 1024, timeout: float = 60.0) -> None:
        if not (base_url.startswith("http://127.0.0.1") or base_url.startswith("http://localhost")):
            raise ValueError("Offline policy violation: embedding server must bind to loopback only.")
        self.base_url = base_url.rstrip("/")
        self._dim = dim
        self.timeout = timeout

    @property
    def dimension(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(f"{self.base_url}/v1/embeddings", json={"input": texts})
            resp.raise_for_status()
            payload = resp.json()
        vectors = [item["embedding"] for item in sorted(payload["data"], key=lambda x: x["index"])]
        arr = np.asarray(vectors, dtype=np.float32)
        self._dim = int(arr.shape[1])
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return arr / norms
