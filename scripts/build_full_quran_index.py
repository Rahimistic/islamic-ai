"""Resumable, auto-recovering builder for the full 6,236-ayah Quran neural FAISS index."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import numpy as np

from bench.neural_retrieval_bench import (
    Qwen3LocalEmbedder,
    build_compact_ayah_docs,
    start_embedding_server,
)
from islamic_ai.config import AppConfig
from islamic_ai.knowledge.database import KnowledgeDB
from islamic_ai.retrieval.vector_store import FaissVectorStore


def _stop_proc(proc: subprocess.Popen[bytes] | None) -> None:
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def main() -> int:
    cfg = AppConfig()
    emb_model = cfg.paths.models_dir / "retrieval" / "Qwen3-Embedding-0.6B-Q8_0.gguf"
    ckpt_dir = cfg.paths.indexes_dir / "checkpoints_quran_full"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    idx_path = cfg.paths.indexes_dir / "quran_qwen3_06b_full.faiss"
    meta_path = cfg.paths.indexes_dir / "quran_qwen3_06b_full.meta.json"

    with KnowledgeDB(cfg.paths.db_path, read_only=True) as db:
        cids, docs = build_compact_ayah_docs(db)

    total = len(docs)
    chunk_size = 128
    proc: subprocess.Popen[bytes] | None = start_embedding_server(cfg, emb_model, port=8082)
    embedder = Qwen3LocalEmbedder(base_url="http://127.0.0.1:8082", is_query=False)
    t0 = time.perf_counter()
    all_parts: list[np.ndarray] = []

    try:
        for start in range(0, total, chunk_size):
            end = min(start + chunk_size, total)
            part_file = ckpt_dir / f"part_{start:04d}_{end:04d}.npy"
            if part_file.exists():
                vecs = np.load(part_file)
                all_parts.append(vecs)
                print(f"[{end:4d}/{total}] resumed={part_file.name}", flush=True)
                continue

            # Auto-retry with server restart on any transient timeout so overnight run never aborts
            vecs = None
            for attempt in range(1, 4):
                try:
                    vecs = embedder.embed(docs[start:end], batch_size=4, apply_query_prefix=False)
                    break
                except Exception as exc:
                    print(f"  WARN chunk {start}-{end} attempt {attempt} failed: {exc}; restarting server...", flush=True)
                    _stop_proc(proc)
                    time.sleep(2.0)
                    proc = start_embedding_server(cfg, emb_model, port=8082)
            if vecs is None:
                raise RuntimeError(f"Failed to embed chunk {start}-{end} after 3 attempts.")

            np.save(part_file, vecs)
            all_parts.append(vecs)
            elapsed = time.perf_counter() - t0
            rate = end / max(elapsed, 0.1)
            eta_min = (total - end) / max(rate, 0.01) / 60.0
            print(
                f"[{end:4d}/{total}] saved={part_file.name} elapsed={elapsed/60:.1f}m "
                f"rate={rate:.2f} ayahs/s ETA={eta_min:.0f}m",
                flush=True,
            )

        full_vecs = np.vstack(all_parts)
        vs = FaissVectorStore(dimension=int(full_vecs.shape[1]))
        vs.build(cids, full_vecs)
        vs.save(idx_path, meta_path)
        print(
            f"DONE: Built full {total}-ayah FAISS index -> {idx_path} "
            f"({idx_path.stat().st_size / (1024**2):.2f} MB) in {(time.perf_counter() - t0) / 60:.1f}m",
            flush=True,
        )
    finally:
        _stop_proc(proc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
