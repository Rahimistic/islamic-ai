"""Phase 3B — Neural Embedding Benchmark (Qwen3-Embedding-0.6B-Q8_0) on real Quran ayahs.

Supports:
  --mode stratified (default, ~3-4 min on CPU): all 30 ground-truth target ayahs + 270 hard
    distractors from the same Surahs (1, 2, 5, 17, 24, 108, 112, 114) to measure exact
    FTS5 vs. Hash FAISS vs. Qwen3-Embedding-0.6B delta before committing to an ~80-min full CPU index.
  --mode full: resumable checkpointed indexing of all 6,236 ayahs into indexes/quran_qwen3_06b.faiss.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import httpx
import numpy as np
import psutil

from bench.quran_retrieval_bench import _NoOpReranker, _score_rankings, get_real_quran_eval_queries
from islamic_ai.config import AppConfig
from islamic_ai.knowledge.database import KnowledgeDB
from islamic_ai.retrieval.embeddings import EmbeddingProvider
from islamic_ai.retrieval.engine import HybridRetrievalEngine
from islamic_ai.retrieval.reranker import LexicalOverlapReranker
from islamic_ai.retrieval.vector_store import FaissVectorStore

QUERY_INSTRUCTION = "Instruct: Given a question in Arabic, Urdu, or English, retrieve the most relevant Quranic verse.\nQuery: "


class Qwen3LocalEmbedder(EmbeddingProvider):
    """Loopback-only llama-server (--embedding --pooling last) client for Qwen3-Embedding."""

    def __init__(self, base_url: str = "http://127.0.0.1:8082", dim: int = 1024, is_query: bool = True) -> None:
        self.base_url = base_url.rstrip("/")
        self._dim = dim
        self.is_query = is_query

    @property
    def dimension(self) -> int:
        return self._dim

    def embed(self, texts: list[str], batch_size: int = 8, apply_query_prefix: bool | None = None) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        use_prefix = self.is_query if apply_query_prefix is None else apply_query_prefix
        all_vecs: list[list[float]] = []
        with httpx.Client(timeout=300.0) as client:
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                if use_prefix:
                    batch = [QUERY_INSTRUCTION + t for t in batch]
                resp = client.post(f"{self.base_url}/v1/embeddings", json={"input": batch})
                resp.raise_for_status()
                payload = resp.json()
                for item in sorted(payload["data"], key=lambda x: x["index"]):
                    all_vecs.append(item["embedding"])
        arr = np.asarray(all_vecs, dtype=np.float32)
        self._dim = int(arr.shape[1])
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return arr / norms


def start_embedding_server(cfg: AppConfig, model_path: Path, port: int = 8082) -> subprocess.Popen[bytes]:
    server_exe = cfg.paths.runtime_dir / "llama-server.exe"
    cmd = [
        str(server_exe),
        "-m", str(model_path),
        "--embedding",
        "--pooling", "last",
        "--parallel", "1",
        "--host", "127.0.0.1",
        "--port", str(port),
        "-t", str(cfg.hardware.physical_cores),
        "-c", "4096",
        "-ub", "4096",
        "-b", "4096",
        "-fa", "on",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    deadline = time.perf_counter() + 90.0
    with httpx.Client(timeout=2.0) as client:
        while time.perf_counter() < deadline:
            if proc.poll() is not None:
                err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
                raise RuntimeError(f"Embedding server exited ({proc.returncode}): {err[-500:]}")
            try:
                if client.get(f"http://127.0.0.1:{port}/health").status_code == 200:
                    return proc
            except httpx.HTTPError:
                pass
            time.sleep(0.3)
    proc.terminate()
    raise TimeoutError("Embedding server did not become ready in time.")


def build_compact_ayah_docs(db: KnowledgeDB) -> tuple[list[str], list[str]]:
    """Build clean multilingual (AR + EN + UR) passages for all 6,236 approved ayahs."""
    rows = db.conn.execute(
        """
        SELECT q.surah_no, q.ayah_no, q.surah_name_en, q.text_imlaei,
               MAX(CASE WHEN t.language = 'en' THEN t.text ELSE '' END) AS en_text,
               MAX(CASE WHEN t.language = 'ur' THEN t.text ELSE '' END) AS ur_text
        FROM quran_ayahs q
        JOIN sources s ON q.source_id = s.source_id
        LEFT JOIN quran_translations t ON q.surah_no = t.surah_no AND q.ayah_no = t.ayah_no
        WHERE s.approval_status = 'approved'
        GROUP BY q.surah_no, q.ayah_no
        ORDER BY q.surah_no, q.ayah_no
        """
    ).fetchall()
    cids: list[str] = []
    docs: list[str] = []
    for r in rows:
        cids.append(f"Q:{r['surah_no']}:{r['ayah_no']}")
        docs.append(f"Surah {r['surah_name_en']} {r['surah_no']}:{r['ayah_no']} | {r['text_imlaei']} | {r['en_text']} | {r['ur_text']}")
    return cids, docs


def select_stratified_subset(
    cids: list[str], docs: list[str], target_ids: set[str], max_total: int = 300
) -> tuple[list[str], list[str]]:
    """Select all ground-truth target ayahs + hard distractors from the same Surahs."""
    target_surahs = {int(cid.split(":")[1]) for cid in target_ids}
    selected_idx: list[int] = []
    seen: set[int] = set()
    # 1. Include all target ayahs first
    for i, cid in enumerate(cids):
        if cid in target_ids:
            selected_idx.append(i)
            seen.add(i)
    # 2. Fill remaining slots with hard distractors from the same Surahs (stride-sampled)
    same_surah_pool = [i for i, cid in enumerate(cids) if i not in seen and int(cid.split(":")[1]) in target_surahs]
    needed = max_total - len(selected_idx)
    if needed > 0 and same_surah_pool:
        step = max(1, len(same_surah_pool) // needed)
        for i in same_surah_pool[::step][:needed]:
            selected_idx.append(i)
            seen.add(i)
    selected_idx.sort()
    return [cids[i] for i in selected_idx], [docs[i] for i in selected_idx]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["stratified", "full"], default="stratified")
    parser.add_argument("--subset-size", type=int, default=300)
    args = parser.parse_args(argv)

    cfg = AppConfig()
    emb_model = cfg.paths.models_dir / "retrieval" / "Qwen3-Embedding-0.6B-Q8_0.gguf"
    suffix = "full" if args.mode == "full" else f"stratified_{args.subset_size}"
    idx_path = cfg.paths.indexes_dir / f"quran_qwen3_06b_{suffix}.faiss"
    meta_path = cfg.paths.indexes_dir / f"quran_qwen3_06b_{suffix}.meta.json"

    proc = start_embedding_server(cfg, emb_model, port=8082)
    try:
        server_ram_gb = round(psutil.Process(proc.pid).memory_info().rss / (1024**3), 3)
        print(f"Embedding server ready (RSS: {server_ram_gb:.3f} GB, mode={args.mode})")
        embedder = Qwen3LocalEmbedder(base_url="http://127.0.0.1:8082", is_query=True)
        queries = get_real_quran_eval_queries()
        target_ids = {cid for q in queries for cid in q.expected_ids}

        with KnowledgeDB(cfg.paths.db_path, read_only=True) as db:
            if idx_path.exists() and meta_path.exists():
                print(f"Loading cached FAISS index: {idx_path}")
                vector_store = FaissVectorStore.load(idx_path, meta_path)
                index_time_s = 0.0
            else:
                all_cids, all_docs = build_compact_ayah_docs(db)
                if args.mode == "stratified":
                    cids, docs = select_stratified_subset(all_cids, all_docs, target_ids, max_total=args.subset_size)
                else:
                    cids, docs = all_cids, all_docs

                print(f"Embedding {len(docs)} ayahs with Qwen3-Embedding-0.6B-Q8_0 (batch_size=8)...")
                t0 = time.perf_counter()
                all_chunks: list[np.ndarray] = []
                step = 32
                for i in range(0, len(docs), step):
                    chunk_vecs = embedder.embed(docs[i : i + step], batch_size=8, apply_query_prefix=False)
                    all_chunks.append(chunk_vecs)
                    done = min(i + step, len(docs))
                    if done % 64 == 0 or done == len(docs):
                        elapsed = time.perf_counter() - t0
                        print(f"  [{done:4d}/{len(docs)}] {elapsed:.1f}s ({done / max(elapsed, 0.1):.2f} ayahs/s)")
                full_vecs = np.vstack(all_chunks)
                vector_store = FaissVectorStore(dimension=int(full_vecs.shape[1]))
                vector_store.build(cids, full_vecs)
                vector_store.save(idx_path, meta_path)
                index_time_s = round(time.perf_counter() - t0, 2)
                print(f"Saved FAISS index ({idx_path.stat().st_size / (1024**2):.2f} MB) in {index_time_s}s")

            hybrid_no_rerank = HybridRetrievalEngine(
                db=db, embedder=embedder, vector_store=vector_store, reranker=_NoOpReranker()
            )
            hybrid_with_rerank = HybridRetrievalEngine(
                db=db, embedder=embedder, vector_store=vector_store, reranker=LexicalOverlapReranker()
            )

            modes = {
                "F_qwen3_emb_faiss_only": lambda q: [
                    cid for cid, _ in vector_store.search(embedder.embed([q], apply_query_prefix=True), top_k=10)
                ],
                "G_hybrid_exact_fts5_qwen3_no_rerank": lambda q: [
                    i.citation_id for i in hybrid_no_rerank.retrieve(q, top_k=10).items
                ],
                "H_hybrid_exact_fts5_qwen3_lexical_rerank": lambda q: [
                    i.citation_id for i in hybrid_with_rerank.retrieve(q, top_k=10).items
                ],
            }

            peak_ram_gb = round(psutil.Process(proc.pid).memory_info().rss / (1024**3), 3)
            report: dict = {
                "mode": args.mode,
                "indexed_ayahs": len(vector_store.citation_ids),
                "embedding_model": emb_model.name,
                "embedding_dim": vector_store.dimension,
                "index_build_s": index_time_s,
                "index_size_mb": round(idx_path.stat().st_size / (1024**2), 2),
                "embedding_server_peak_ram_gb": peak_ram_gb,
                "modes": {},
            }

            print(f"\n{'Mode':42s} {'R@1':>6s} {'R@5':>6s} {'R@10':>6s} {'MRR@10':>8s} {'ms/q':>7s}")
            print("-" * 80)
            for mode_name, fn in modes.items():
                totals = [0.0, 0.0, 0.0, 0.0]
                by_cat: dict[str, list[list[float]]] = {}
                t0 = time.perf_counter()
                for q in queries:
                    ranked = fn(q.query)
                    metrics = _score_rankings(ranked, q.expected_ids)
                    for i in range(4):
                        totals[i] += metrics[i]
                    by_cat.setdefault(q.category, []).append(list(metrics))
                avg_ms = round(((time.perf_counter() - t0) * 1000.0) / len(queries), 2)
                n = len(queries)
                cat_summary = {
                    cat: {
                        "count": len(vals),
                        "recall_at_1": round(sum(v[0] for v in vals) / len(vals), 3),
                        "recall_at_5": round(sum(v[1] for v in vals) / len(vals), 3),
                        "mrr_at_10": round(sum(v[3] for v in vals) / len(vals), 3),
                    }
                    for cat, vals in by_cat.items()
                }
                d = {
                    "recall_at_1": round(totals[0] / n, 3),
                    "recall_at_5": round(totals[1] / n, 3),
                    "recall_at_10": round(totals[2] / n, 3),
                    "mrr_at_10": round(totals[3] / n, 3),
                    "avg_latency_ms": avg_ms,
                    "by_category": cat_summary,
                }
                report["modes"][mode_name] = d
                print(f"{mode_name:42s} {d['recall_at_1']:6.3f} {d['recall_at_5']:6.3f} {d['recall_at_10']:6.3f} {d['mrr_at_10']:8.3f} {d['avg_latency_ms']:7.2f}")

            print("\n--- Breakdown by Category (F: Qwen3-Embedding-0.6B Only) ---")
            for cat, cd in report["modes"]["F_qwen3_emb_faiss_only"]["by_category"].items():
                print(f"  {cat:24s} (n={cd['count']}) R@1={cd['recall_at_1']:.3f} R@5={cd['recall_at_5']:.3f} MRR@10={cd['mrr_at_10']:.3f}")

            print("\n--- Breakdown by Category (G: Exact + FTS5 + Qwen3-Embedding RRF) ---")
            for cat, cd in report["modes"]["G_hybrid_exact_fts5_qwen3_no_rerank"]["by_category"].items():
                print(f"  {cat:24s} (n={cd['count']}) R@1={cd['recall_at_1']:.3f} R@5={cd['recall_at_5']:.3f} MRR@10={cd['mrr_at_10']:.3f}")

            out_path = cfg.paths.bench_results_dir / f"quran_neural_retrieval_{suffix}.json"
            out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"\nSaved report -> {out_path}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
