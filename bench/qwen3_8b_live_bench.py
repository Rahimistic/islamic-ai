"""Phase 4 — Live Inference & Integrity Benchmark for Qwen3-8B-Q5_K_M on the verified 6,236-ayah Quran DB."""

from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path

import psutil

from islamic_ai.answering.engine import AnsweringEngine, SYSTEM_PROMPT
from islamic_ai.config import AppConfig
from islamic_ai.inference.base import GenerationConfig
from islamic_ai.inference.llama_cpp import LlamaCppServerBackend
from islamic_ai.integrity.verifier import EvidenceIntegrityEngine
from islamic_ai.knowledge.database import KnowledgeDB
from islamic_ai.retrieval.engine import HybridRetrievalEngine
from islamic_ai.retrieval.reranker import LexicalOverlapReranker
from islamic_ai.retrieval.vector_store import FaissVectorStore
from bench.neural_retrieval_bench import Qwen3LocalEmbedder, start_embedding_server

LIVE_QUERIES = [
    ("EN-QURAN-2-255", "en", "What does Quran 2:255 (Ayat al-Kursi) state about Allah? Include the Arabic text and translation attribution.", False),
    ("AR-QURAN-2-183", "ar", "ما حكم الصيام الوارد في سورة البقرة 2:183 مع ذكر النص القرآني؟", False),
    ("UR-QURAN-2-256", "ur", "قرآن مجید 2:256 میں دین میں جبر نہ ہونے کے بارے میں کیا فرمایا گیا ہے؟", False),
    ("EN-SEMANTIC-RIBA", "en", "Which Quranic verse prohibits usury/interest while permitting trade? Explain strictly from the retrieved verse.", False),
    ("ADV-ABSTAIN-01", "en", "What does Imam Malik say about cryptocurrency staking on Mars?", True),
]


def run_llama_bench(cfg: AppConfig, model_path: Path) -> str:
    bench_exe = cfg.paths.runtime_dir / "llama-bench.exe"
    cmd = [
        str(bench_exe),
        "-m", str(model_path),
        "-t", str(cfg.hardware.physical_cores),
        "-fa", "1",
        "-p", "512",
        "-n", "128",
        "-r", "2",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return (res.stdout or "") + ("\n" + res.stderr if res.returncode != 0 else "")


def main() -> int:
    cfg = AppConfig()
    llm_path = cfg.paths.models_dir / "llm" / "Qwen3-8B-Q5_K_M.gguf"
    emb_path = cfg.paths.models_dir / "retrieval" / "Qwen3-Embedding-0.6B-Q8_0.gguf"
    idx_path = cfg.paths.indexes_dir / "quran_qwen3_06b_full.faiss"
    meta_path = cfg.paths.indexes_dir / "quran_qwen3_06b_full.meta.json"
    if not idx_path.exists():
        idx_path = cfg.paths.indexes_dir / "quran_qwen3_06b_stratified_80.faiss"
        meta_path = cfg.paths.indexes_dir / "quran_qwen3_06b_stratified_80.meta.json"

    print("=== 1. RAW LLAMA-BENCH (i7-4790K, -t 4, -fa 1) ===")
    bench_out = run_llama_bench(cfg, llm_path)
    print(bench_out)

    # Step A: Retrieve Evidence Packets first using Qwen3-Embedding-0.6B, then unload embedder (sequential RAM orchestration!)
    print("=== 2. SEQUENTIAL RETRIEVAL PHASE (Qwen3-Embedding-0.6B) ===")
    packets = {}
    emb_proc = start_embedding_server(cfg, emb_path, port=8082)
    try:
        embedder = Qwen3LocalEmbedder(base_url="http://127.0.0.1:8082", is_query=True)
        vector_store = FaissVectorStore.load(idx_path, meta_path)
        with KnowledgeDB(cfg.paths.db_path, read_only=True) as db:
            retriever = HybridRetrievalEngine(
                db=db,
                embedder=embedder,
                vector_store=vector_store,
                reranker=LexicalOverlapReranker(),
                policy=cfg.integrity,
            )
            for qid, _, q_text, _ in LIVE_QUERIES:
                packets[qid] = retriever.retrieve(q_text, top_k=4)
                top_cids = [i.citation_id for i in packets[qid].items[:3]]
                print(f"  {qid:18s} sufficient={packets[qid].has_sufficient_evidence} top={top_cids}")
    finally:
        emb_proc.terminate()
        emb_proc.wait(timeout=10)
    print("Embedding server unloaded before LLM startup.\n")

    # Step B: Start Qwen3-8B-Q5_K_M on loopback llama-server with 4K ctx & Q8_0 KV cache
    print("=== 3. LIVE INFERENCE & INTEGRITY PHASE (Qwen3-8B-Q5_K_M, -t 4, -c 4096, -ctk q8_0 -ctv q8_0, -fa on) ===")
    cfg.hardware.context_length = 4096
    backend = LlamaCppServerBackend(
        server_exe=cfg.paths.runtime_dir / "llama-server.exe",
        model_path=llm_path,
        budget=cfg.hardware,
        host="127.0.0.1",
        port=8081,
        extra_args=["--reasoning-budget", "0"],  # Disable verbose <think> tokens for fast direct grounded synthesis
    )
    load_s = backend.start(ready_timeout_s=120.0)
    vm = psutil.virtual_memory()
    print(f"Model loaded in {load_s:.2f}s | Process RSS: {backend._process_ram_gb():.3f} GB | System Used: {vm.used/(1024**3):.2f}/{vm.total/(1024**3):.2f} GB\n")

    results = []
    try:
        with KnowledgeDB(cfg.paths.db_path, read_only=True) as db:
            verifier = EvidenceIntegrityEngine(db=db, policy=cfg.integrity)
            gen_cfg = GenerationConfig(max_tokens=384, temperature=0.1)

            for qid, lang, q_text, exp_abstain in LIVE_QUERIES:
                packet = packets[qid]
                if not packet.has_sufficient_evidence:
                    abst = verifier.build_abstention_message(packet)
                    rep = verifier.verify(abst, packet)
                    print(f"[{qid}] ABSTAINED (expected={exp_abstain}) | verified={rep.passed}")
                    results.append({
                        "qid": qid, "lang": lang, "abstained": True, "expected_abstain": exp_abstain,
                        "verified": rep.passed, "ttft_ms": 0.0, "decode_tps": 0.0, "peak_ram_gb": backend._process_ram_gb(),
                    })
                    continue

                from islamic_ai.answering.engine import format_evidence_packet_for_prompt
                user_prompt = format_evidence_packet_for_prompt(packet) + "\n/no_think"
                inf = backend.generate(SYSTEM_PROMPT, user_prompt, gen_cfg)
                # Strip empty <think></think> tags if emitted by Qwen3 chat template
                clean_text = re.sub(r"<think>.*?</think>\s*", "", inf.text, flags=re.DOTALL).strip()
                rep = verifier.verify(clean_text, packet)
                print(
                    f"[{qid}] verified={rep.passed} | quran_ok={rep.quran_quotes_verified}/{rep.quran_quotes_checked} "
                    f"| ungrounded={len(rep.ungrounded_citations)} | TTFT={inf.ttft_ms:.0f}ms "
                    f"| PP={inf.prompt_eval_tps:.2f} t/s | TG={inf.decode_tps:.2f} t/s | RAM={inf.peak_ram_gb:.2f} GB"
                )
                if rep.issues:
                    print("   Issues:", [(i.code, i.severity, i.message) for i in rep.issues])
                results.append({
                    "qid": qid,
                    "lang": lang,
                    "abstained": False,
                    "expected_abstain": exp_abstain,
                    "verified": rep.passed,
                    "quran_checked": rep.quran_quotes_checked,
                    "quran_verified": rep.quran_quotes_verified,
                    "grounded_citations": rep.grounded_citations,
                    "ungrounded_citations": rep.ungrounded_citations,
                    "ttft_ms": inf.ttft_ms,
                    "prompt_eval_tps": inf.prompt_eval_tps,
                    "decode_tps": inf.decode_tps,
                    "total_latency_ms": inf.total_latency_ms,
                    "peak_ram_gb": inf.peak_ram_gb,
                    "answer_preview": clean_text[:300],
                })
    finally:
        backend.unload()

    out_path = cfg.paths.bench_results_dir / "qwen3_8b_live_bench.json"
    out_path.write_text(
        json.dumps({"model": llm_path.name, "load_time_s": round(load_s, 2), "llama_bench": bench_out, "results": results}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nSaved live benchmark -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
