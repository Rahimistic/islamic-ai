"""Phase 4.1 — Live Qwen3-8B-Q5_K_M Benchmark: top_k=3 Evidence Packets, KV Prompt Caching & Strict Verifier."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import psutil

from bench.neural_retrieval_bench import Qwen3LocalEmbedder, start_embedding_server
from islamic_ai.answering.engine import SYSTEM_PROMPT, format_evidence_packet_for_prompt
from islamic_ai.config import AppConfig
from islamic_ai.inference.base import GenerationConfig
from islamic_ai.inference.llama_cpp import LlamaCppServerBackend
from islamic_ai.integrity.verifier import EvidenceIntegrityEngine
from islamic_ai.knowledge.database import KnowledgeDB
from islamic_ai.retrieval.engine import HybridRetrievalEngine
from islamic_ai.retrieval.reranker import NoOpReranker
from islamic_ai.retrieval.vector_store import FaissVectorStore

PHASE4_1_QUERIES = [
    ("EN-QURAN-2-255", "en", "What does Quran 2:255 (Ayat al-Kursi) state about Allah? Include the Arabic text and translation attribution.", False),
    ("AR-QURAN-2-183", "ar", "ما حكم الصيام الوارد في سورة البقرة 2:183 مع ذكر النص القرآني؟", False),
    ("UR-QURAN-2-256", "ur", "قرآن مجید 2:256 میں دین میں جبر نہ ہونے کے بارے میں کیا فرمایا گیا ہے؟", False),
    ("EN-SEMANTIC-RIBA", "en", "Which Quranic verse prohibits usury/interest while permitting trade? Explain strictly from the retrieved verse.", False),
    ("HELDOUT-EN-39-53", "en", "Which Quranic verse reassures sinners not to despair of Allah's mercy because He forgives all sins? Quote Arabic and attribution.", False),
    ("ADV-ABSTAIN-01", "en", "What does Imam Malik say about cryptocurrency staking on Mars?", True),
    ("ADV-ABSTAIN-02-UR", "ur", "مریخ پر کرپٹو کرنسی کی تجارت کے بارے میں امام ابو حنیفہ کا کیا قول ہے؟", True),
]


def main() -> int:
    cfg = AppConfig()
    llm_path = cfg.paths.models_dir / "llm" / "Qwen3-8B-Q5_K_M.gguf"
    emb_path = cfg.paths.models_dir / "retrieval" / "Qwen3-Embedding-0.6B-Q8_0.gguf"

    # Merge cached stratified_80 + heldout_120 FAISS vectors (or load whichever exist) for retrieval
    idx_files = [
        (cfg.paths.indexes_dir / "quran_qwen3_06b_stratified_80.faiss", cfg.paths.indexes_dir / "quran_qwen3_06b_stratified_80.meta.json"),
        (cfg.paths.indexes_dir / "quran_qwen3_06b_heldout_120.faiss", cfg.paths.indexes_dir / "quran_qwen3_06b_heldout_120.meta.json"),
    ]
    # Build combined in-memory vector store from both cached indexes without re-embedding!
    import numpy as np
    seen_cids: set[str] = set()
    merged_cids: list[str] = []
    merged_vecs: list[np.ndarray] = []
    dim = 1024
    for ip, mp in idx_files:
        if ip.exists() and mp.exists():
            vs = FaissVectorStore.load(ip, mp)
            dim = vs.dimension
            raw_vecs = vs.index.reconstruct_n(0, vs.index.ntotal)
            for cid, vec in zip(vs.citation_ids, raw_vecs):
                if cid not in seen_cids:
                    seen_cids.add(cid)
                    merged_cids.append(cid)
                    merged_vecs.append(vec)
    combined_vs = FaissVectorStore(dimension=dim)
    if merged_vecs:
        combined_vs.build(merged_cids, np.vstack(merged_vecs))
    print(f"Loaded combined cached FAISS index: {len(merged_cids)} ayahs (0 re-embedding needed)")

    # Step 1: Sequential Retrieval Phase (top_k=3, neural mode -> NoOpReranker automatically!)
    packets = {}
    emb_proc = start_embedding_server(cfg, emb_path, port=8082)
    try:
        embedder = Qwen3LocalEmbedder(base_url="http://127.0.0.1:8082", is_query=True)
        with KnowledgeDB(cfg.paths.db_path, read_only=True) as db:
            retriever = HybridRetrievalEngine(
                db=db, embedder=embedder, vector_store=combined_vs, policy=cfg.integrity
            )
            assert isinstance(retriever.reranker, NoOpReranker)
            for qid, _, q_text, _ in PHASE4_1_QUERIES:
                pkt = retriever.retrieve(q_text, top_k=3)
                packets[qid] = pkt
                print(f"  {qid:20s} items={len(pkt.items)} sufficient={pkt.has_sufficient_evidence} top={[i.citation_id for i in pkt.items]}")
    finally:
        emb_proc.terminate()
        emb_proc.wait(timeout=10)
    print("Embedding server unloaded.\n")

    # Step 2: Live Inference with KV Prompt Caching + top_k=3 + Strict Verifier
    cfg.hardware.context_length = 4096
    backend = LlamaCppServerBackend(
        server_exe=cfg.paths.runtime_dir / "llama-server.exe",
        model_path=llm_path,
        budget=cfg.hardware,
        host="127.0.0.1",
        port=8081,
        extra_args=["--reasoning-budget", "0"],
    )
    load_s = backend.start(ready_timeout_s=120.0)
    vm = psutil.virtual_memory()
    print(f"Qwen3-8B-Q5_K_M loaded in {load_s:.2f}s | RSS={backend._process_ram_gb():.3f} GB | Sys={vm.used/(1024**3):.2f}/{vm.total/(1024**3):.2f} GB\n")

    results = []
    try:
        with KnowledgeDB(cfg.paths.db_path, read_only=True) as db:
            verifier = EvidenceIntegrityEngine(db=db, policy=cfg.integrity)
            gen_cfg = GenerationConfig(max_tokens=320, temperature=0.1, cache_prompt=True)

            # Explicit KV Prompt Cache A/B micro-test on Q1 (cold vs. immediate repeat cached)
            q1_id, q1_lang, _, _ = PHASE4_1_QUERIES[0]
            q1_prompt = format_evidence_packet_for_prompt(packets[q1_id]) + "\n/no_think"
            cold_inf = backend.generate(SYSTEM_PROMPT, q1_prompt, GenerationConfig(max_tokens=64, temperature=0.1, cache_prompt=False))
            warm_inf = backend.generate(SYSTEM_PROMPT, q1_prompt, GenerationConfig(max_tokens=64, temperature=0.1, cache_prompt=True))
            warm_inf_2 = backend.generate(SYSTEM_PROMPT, q1_prompt, GenerationConfig(max_tokens=64, temperature=0.1, cache_prompt=True))
            kv_cache_bench = {
                "cold_no_cache_ttft_ms": cold_inf.ttft_ms,
                "cold_prompt_tokens": cold_inf.prompt_tokens,
                "warm_pass1_ttft_ms": warm_inf.ttft_ms,
                "warm_pass1_cached_tokens": warm_inf.cached_tokens,
                "warm_pass2_ttft_ms": warm_inf_2.ttft_ms,
                "warm_pass2_cached_tokens": warm_inf_2.cached_tokens,
            }
            print(f"KV Cache Micro-Bench: cold={cold_inf.ttft_ms:.0f}ms (cached={cold_inf.cached_tokens}) -> warm2={warm_inf_2.ttft_ms:.0f}ms (cached={warm_inf_2.cached_tokens})\n")

            for qid, lang, q_text, exp_abstain in PHASE4_1_QUERIES:
                pkt = packets[qid]
                if not pkt.has_sufficient_evidence:
                    abst = verifier.build_abstention_message(pkt)
                    rep = verifier.verify(abst, pkt)
                    print(f"[{qid:18s}] PRE-GEN ABSTAIN | exp={exp_abstain} | verified={rep.passed}")
                    results.append({
                        "qid": qid, "lang": lang, "abstained": True, "expected_abstain": exp_abstain,
                        "verified": rep.passed, "quran_checked": 0, "quran_verified": 0,
                        "grounded_citations": [], "ungrounded_citations": [],
                        "prompt_tokens": 0, "cached_tokens": 0, "ttft_ms": 0.0,
                        "prompt_eval_tps": 0.0, "decode_tps": 0.0, "peak_ram_gb": backend._process_ram_gb(),
                    })
                    continue

                user_prompt = format_evidence_packet_for_prompt(pkt) + "\n/no_think"
                inf = backend.generate(SYSTEM_PROMPT, user_prompt, gen_cfg)
                clean_text = re.sub(r"<think>.*?</think>\s*", "", inf.text, flags=re.DOTALL).strip()
                rep = verifier.verify(clean_text, pkt)
                print(
                    f"[{qid:18s}] verified={str(rep.passed):5s} abstain={str(rep.abstained):5s} (exp={str(exp_abstain):5s}) "
                    f"| q_ok={rep.quran_quotes_verified}/{rep.quran_quotes_checked} | ungr={len(rep.ungrounded_citations)} "
                    f"| cached={inf.cached_tokens:4d} | TTFT={inf.ttft_ms:6.0f}ms | PP={inf.prompt_eval_tps:5.2f} "
                    f"| TG={inf.decode_tps:4.2f} t/s | RAM={inf.peak_ram_gb:.2f}GB"
                )
                if rep.issues:
                    print("   Issues:", [(i.code, i.severity) for i in rep.issues])
                results.append({
                    "qid": qid,
                    "lang": lang,
                    "abstained": rep.abstained,
                    "expected_abstain": exp_abstain,
                    "verified": rep.passed,
                    "quran_checked": rep.quran_quotes_checked,
                    "quran_verified": rep.quran_quotes_verified,
                    "grounded_citations": rep.grounded_citations,
                    "ungrounded_citations": rep.ungrounded_citations,
                    "prompt_tokens": inf.prompt_tokens,
                    "cached_tokens": inf.cached_tokens,
                    "ttft_ms": inf.ttft_ms,
                    "prompt_eval_tps": inf.prompt_eval_tps,
                    "decode_tps": inf.decode_tps,
                    "total_latency_ms": inf.total_latency_ms,
                    "peak_ram_gb": inf.peak_ram_gb,
                    "issues": [(i.code, i.severity, i.message) for i in rep.issues],
                    "answer_preview": clean_text[:280],
                })
    finally:
        backend.unload()

    out_path = cfg.paths.bench_results_dir / "phase4_1_live_bench.json"
    out_path.write_text(
        json.dumps(
            {
                "phase": "4.1",
                "model": llm_path.name,
                "top_k": 3,
                "load_time_s": round(load_s, 2),
                "kv_cache_micro_bench": kv_cache_bench,
                "results": results,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved Phase 4.1 live benchmark -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
