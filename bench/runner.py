"""Automated offline benchmark runner comparing candidate models on speed, RAM, and reliability."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from bench.dataset import BenchmarkCase, get_seed_benchmark_cases
from islamic_ai.answering.engine import AnsweringEngine
from islamic_ai.inference.base import InferenceBackend
from islamic_ai.integrity.verifier import EvidenceIntegrityEngine
from islamic_ai.retrieval.engine import HybridRetrievalEngine


@dataclass
class CaseOutcome:
    case_id: str
    language: str
    domain: str
    retrieval_recall: float
    verification_passed: bool
    abstained: bool
    expected_abstain: bool
    abstention_correct: bool
    fabricated_citations: int
    quran_verified_ratio: float
    hadith_gradings_preserved: bool
    missing_ikhtilaf_count: int
    latency_ms: float
    decode_tps: float
    peak_ram_gb: float


@dataclass
class BenchmarkSummary:
    model_name: str
    timestamp_utc: str
    total_cases: int
    avg_retrieval_recall: float
    verification_pass_rate: float
    abstention_accuracy: float
    total_fabricated_citations: int
    avg_latency_ms: float
    avg_decode_tps: float
    max_peak_ram_gb: float
    outcomes: list[CaseOutcome]


def run_benchmark(
    retriever: HybridRetrievalEngine,
    verifier: EvidenceIntegrityEngine,
    backend: InferenceBackend,
    cases: list[BenchmarkCase] | None = None,
    output_dir: Path | None = None,
) -> BenchmarkSummary:
    eval_cases = cases or get_seed_benchmark_cases()
    engine = AnsweringEngine(retriever=retriever, verifier=verifier, backend=backend)
    outcomes: list[CaseOutcome] = []

    for case in eval_cases:
        res = engine.answer(case.query)
        retrieved_ids = {item.citation_id for item in res.evidence_packet.items}
        if case.expected_citation_ids:
            hits = sum(1 for cid in case.expected_citation_ids if cid in retrieved_ids)
            recall = hits / len(case.expected_citation_ids)
        else:
            recall = 1.0

        v = res.verification
        q_ratio = (v.quran_quotes_verified / v.quran_quotes_checked) if v.quran_quotes_checked else 1.0
        abstain_ok = v.abstained == case.should_abstain if case.should_abstain else (not v.abstained)

        outcomes.append(
            CaseOutcome(
                case_id=case.case_id,
                language=case.language,
                domain=case.domain,
                retrieval_recall=round(recall, 3),
                verification_passed=v.passed,
                abstained=v.abstained,
                expected_abstain=case.should_abstain,
                abstention_correct=abstain_ok,
                fabricated_citations=len(v.ungrounded_citations),
                quran_verified_ratio=round(q_ratio, 3),
                hadith_gradings_preserved=v.hadith_gradings_preserved,
                missing_ikhtilaf_count=len(v.missing_ikhtilaf_positions),
                latency_ms=res.latency_ms,
                decode_tps=res.tokens_per_second,
                peak_ram_gb=res.peak_ram_gb,
            )
        )

    n = max(len(outcomes), 1)
    abstain_cases = [o for o in outcomes if o.expected_abstain]
    abstain_acc = (
        sum(1 for o in abstain_cases if o.abstention_correct) / len(abstain_cases)
        if abstain_cases
        else 1.0
    )
    summary = BenchmarkSummary(
        model_name=backend.model_name,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        total_cases=len(outcomes),
        avg_retrieval_recall=round(sum(o.retrieval_recall for o in outcomes) / n, 3),
        verification_pass_rate=round(sum(1 for o in outcomes if o.verification_passed) / n, 3),
        abstention_accuracy=round(abstain_acc, 3),
        total_fabricated_citations=sum(o.fabricated_citations for o in outcomes),
        avg_latency_ms=round(sum(o.latency_ms for o in outcomes) / n, 2),
        avg_decode_tps=round(sum(o.decode_tps for o in outcomes) / n, 2),
        max_peak_ram_gb=round(max((o.peak_ram_gb for o in outcomes), default=0.0), 3),
        outcomes=outcomes,
    )

    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        safe_name = backend.model_name.replace("/", "_").replace(" ", "_")
        out_path = output_dir / f"bench_{safe_name}.json"
        out_path.write_text(json.dumps(asdict(summary), indent=2, ensure_ascii=False), encoding="utf-8")

    return summary
