"""Local FAISS vector store mapped to KnowledgeDB citation IDs."""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np


class FaissVectorStore:
    """Stores L2-normalized dense vectors for cosine similarity search via IndexFlatIP."""

    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self.index: faiss.Index = faiss.IndexFlatIP(dimension)
        self.citation_ids: list[str] = []

    def build(self, citation_ids: list[str], embeddings: np.ndarray) -> None:
        if len(citation_ids) != embeddings.shape[0]:
            raise ValueError("Mismatch between citation_ids and embeddings row count.")
        self.dimension = int(embeddings.shape[1]) if embeddings.size else self.dimension
        self.index = faiss.IndexFlatIP(self.dimension)
        if embeddings.size:
            vecs = np.ascontiguousarray(embeddings, dtype=np.float32)
            faiss.normalize_L2(vecs)
            self.index.add(vecs)
        self.citation_ids = list(citation_ids)

    def search(self, query_vec: np.ndarray, top_k: int = 20) -> list[tuple[str, float]]:
        if not self.citation_ids or self.index.ntotal == 0:
            return []
        q = np.ascontiguousarray(query_vec.reshape(1, -1), dtype=np.float32)
        faiss.normalize_L2(q)
        k = min(top_k, len(self.citation_ids))
        scores, indices = self.index.search(q, k)
        results: list[tuple[str, float]] = []
        for idx, score in zip(indices[0], scores[0]):
            if 0 <= idx < len(self.citation_ids):
                results.append((self.citation_ids[idx], float(score)))
        return results

    def save(self, index_path: str | Path, meta_path: str | Path) -> None:
        index_p = Path(index_path)
        meta_p = Path(meta_path)
        index_p.parent.mkdir(parents=True, exist_ok=True)
        meta_p.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_p))
        meta_p.write_text(
            json.dumps({"dimension": self.dimension, "citation_ids": self.citation_ids}, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, index_path: str | Path, meta_path: str | Path) -> FaissVectorStore:
        meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
        store = cls(dimension=int(meta["dimension"]))
        store.index = faiss.read_index(str(index_path))
        store.citation_ids = list(meta["citation_ids"])
        return store
