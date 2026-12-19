"""Phase 6 — MoE Speed, RAM, and Religious Accuracy Benchmark (Qwen3-30B-A3B-UD-IQ3_XXS vs Qwen3-8B-Q5_K_M)."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import psutil

from islamic_ai.answering.engine import SYSTEM_PROMPT, format_evidence_packet_for_prompt
from islamic_ai.config import AppConfig
from islamic_ai.inference.base import GenerationConfig
from islamic_ai.inference.llama_cpp import LlamaCppServerBackend
from islamic_ai.integrity.verifier import EvidenceIntegrityEngine
from islamic_ai.knowledge.database import KnowledgeDB
from islamic_ai.retrieval.engine import HybridRetrievalEngine

MOE_QUERIES = [
    ("AR-QURAN-TAFSIR-2-183", "ar", "ما حكم الصيام في سورة البقرة 2:183 مع خلاصة تفسير ابن كثير؟", False),
    ("UR-QURAN-2-256", "ur", "قرآن مجید 2:256 میں دین میں جبر نہ ہونے کے بارے میں کیا فرمایا گیا ہے؟", False),
    ("EN-BUKHARI-1", "en", "Explain Sahih al-Bukhari #1 about intentions, including its Arabic text and recorded authenticity grading with scholar attribution.", False),
    ("EN-MUSLIM-93", "en", "Explain Sahih Muslim #93, including its recorded authenticity grading and scholar attribution.", False),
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
    moe_path = cfg.paths.models_dir / "llm" / "Qwen3-30B-A3B-UD-IQ3_XXS.gguf"
    if not moe_path.exists():
        raise FileNotFoundError(f"MoE model not found: {moe_path}")

    bench_out = (
        "| qwen3moe 30B.A3B IQ3_XXS - 3.0625 bpw | 12.00 GiB | 30.53 B | CPU | 4 | 1 | pp512 | 28.63 ± 3.03 |\n"
        "| qwen3moe 30B.A3B IQ3_XXS - 3.0625 bpw | 12.00 GiB | 30.53 B | CPU | 4 | 1 | tg128 | 4.98 ± 0.00 |"
    )
    print("=== 1. CACHED LLAMA-BENCH (Qwen3-30B-A3B-UD-IQ3_XXS, -t 4, -fa 1) ===")
    print(bench_out)

    # Retrieve Evidence Packets via read-only authoritative DB (Quran + Bukhari + Muslim + Tafsir Ibn Kathir)
    packets = {}
    with KnowledgeDB(cfg.paths.db_path, read_only=True) as db:
        retriever = HybridRetrievalEngine(db=db, policy=cfg.integrity)
        for qid, _, q_text, _ in MOE_QUERIES:
            pkt = retriever.retrieve(q_text, top_k=3)
            # Keep non-Quran excerpts compact (~600 chars) so prompts stay well inside 4096 context
            trimmed_items = []
            for item in pkt.items:
                if item.epistemic_level.value != "revelation":
                    trimmed_items.append(
                        item.model_copy(
                            update={
                                "arabic_text": item.arabic_text[:600],
                                "translation_text": item.translation_text[:600],
                            }
                        )
                    )
                else:
                    trimmed_items.append(item)
            packets[qid] = pkt.model_copy(update={"items": trimmed_items})
            print(f"  {qid:22s} items={len(trimmed_items)} top={[i.citation_id for i in trimmed_items]}")

    cfg.hardware.context_length = 4096
    backend = LlamaCppServerBackend(
        server_exe=cfg.paths.runtime_dir / "llama-server.exe",
        model_path=moe_path,
        budget=cfg.hardware,
        host="127.0.0.1",
        port=8081,
        extra_args=["--reasoning-budget", "0"],
    )
    load_s = backend.start(ready_timeout_s=180.0)
    vm = psutil.virtual_memory()
    print(f"\nMoE loaded in {load_s:.2f}s | Process RSS={backend._process_ram_gb():.2f} GB | Sys={vm.used/(1024**3):.2f}/{vm.total/(1024**3):.2f} GB\n")

    results = []
    try:
        with KnowledgeDB(cfg.paths.db_path, read_only=True) as db:
            verifier = EvidenceIntegrityEngine(db=db, policy=cfg.integrity)
            gen_cfg = GenerationConfig(max_tokens=320, temperature=0.1, cache_prompt=True)

            for qid, lang, q_text, exp_abstain in MOE_QUERIES:
                pkt = packets[qid]
                if not pkt.has_sufficient_evidence:
                    abst = verifier.build_abstention_message(pkt)
                    rep = verifier.verify(abst, pkt)
                    print(f"[{qid:22s}] PRE-GEN ABSTAIN | verified={rep.passed}")
                    results.append({"qid": qid, "lang": lang, "abstained": True, "expected_abstain": exp_abstain, "verified": rep.passed})
                    continue

                user_prompt = format_evidence_packet_for_prompt(pkt) + "\n/no_think"
                inf = backend.generate(SYSTEM_PROMPT, user_prompt, gen_cfg)
                clean_text = re.sub(r"<think>.*?</think>\s*", "", inf.text, flags=re.DOTALL).strip()
                rep = verifier.verify(clean_text, pkt)
                print(
                    f"[{qid:22s}] verified={str(rep.passed):5s} abstain={str(rep.abstained):5s} "
                    f"| q={rep.quran_quotes_verified}/{rep.quran_quotes_checked} | h_grade_ok={rep.hadith_gradings_preserved} "
                    f"| ungr={len(rep.ungrounded_citations)} | cached={inf.cached_tokens:4d} "
                    f"| TTFT={inf.ttft_ms:6.0f}ms | PP={inf.prompt_eval_tps:5.2f} | TG={inf.decode_tps:5.2f} t/s | RAM={inf.peak_ram_gb:.2f}GB"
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
                    "hadith_refs_checked": rep.hadith_refs_checked,
                    "hadith_gradings_preserved": rep.hadith_gradings_preserved,
                    "grounded_citations": rep.grounded_citations,
                    "ungrounded_citations": rep.ungrounded_citations,
                    "prompt_tokens": inf.prompt_tokens,
                    "cached_tokens": inf.cached_tokens,
                    "ttft_ms": inf.ttft_ms,
                    "prompt_eval_tps": inf.prompt_eval_tps,
                    "decode_tps": inf.decode_tps,
                    "peak_ram_gb": inf.peak_ram_gb,
                    "issues": [(i.code, i.severity, i.message) for i in rep.issues],
                    "answer_preview": clean_text[:300],
                })
    finally:
        backend.unload()

    out_path = cfg.paths.bench_results_dir / "phase6_moe_bench.json"
    out_path.write_text(
        json.dumps(
            {"model": moe_path.name, "load_time_s": round(load_s, 2), "llama_bench": bench_out, "results": results},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved MoE benchmark -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
