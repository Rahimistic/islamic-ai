"""9-step source-grounded Answering Engine with mandatory Evidence Integrity verification."""

from __future__ import annotations

import time

from islamic_ai.inference.base import GenerationConfig, InferenceBackend
from islamic_ai.integrity.verifier import EvidenceIntegrityEngine
from islamic_ai.models import AnswerResult, EvidencePacket, Language
from islamic_ai.retrieval.engine import HybridRetrievalEngine

SYSTEM_PROMPT = """You are Islamic AI. Answer directly and concisely using ONLY the Quran, Hadith, and Tafsir in the EVIDENCE PACKET.

RULES:
1. No filler, no generic chatbot disclaimers, no outside knowledge.
2. Do NOT retype full Arabic verses or translations — canonical cards are already shown. Cite sources concisely by tag: [Q:2:183], [H:bukhari:1], [T:ibnkathir_2_183].
3. Check the attached Tafsir context before explaining any Quran ayah. If a retrieved source does not directly answer the question, state that plainly.
4. For every Hadith, state its recorded grade and grading scholar in the first sentence introducing it (e.g., "[H:bukhari:1] — Sahih (Graded by: Imam al-Bukhari)").
5. Clearly distinguish Quran (Revelation), Hadith (Prophetic Narration), and Tafsir (Scholarly Interpretation). Preserve differences of opinion when present.
6. Reply in the user's language (English, Arabic, or Urdu). If evidence is missing, say so plainly and stop.
"""


def format_evidence_packet_for_prompt(packet: EvidencePacket) -> str:
    """Serialize an EvidencePacket into a clear, unambiguous prompt block for the LLM."""
    lang_map = {
        Language.ARABIC: "Arabic",
        Language.URDU: "Urdu",
        Language.ENGLISH: "English",
        Language.MIXED: "the user's primary language",
    }
    lines: list[str] = [
        f"USER QUESTION ({lang_map[packet.detected_language]}): {packet.query}",
        "",
        "=== APPROVED EVIDENCE PACKET ===",
    ]
    for item in packet.items:
        lines.append(f"--- EVIDENCE [{item.citation_id}] ---")
        lines.append(f"Category: {item.epistemic_level.value}")
        lines.append(f"Reference: {item.reference_label}")
        if item.author:
            lines.append(f"Author: {item.author}")
        if item.madhhab_tag:
            lines.append(f"Madhhab/School: {item.madhhab_tag}")
        if item.edition_reference:
            lines.append(f"Edition: {item.edition_reference}")
        if item.gradings:
            grades_str = "; ".join(f"{g.grade} (Graded by: {g.graded_by})" for g in item.gradings)
            lines.append(f"Gradings: {grades_str}")
        if item.arabic_text:
            lines.append(f"Canonical Arabic: «{item.arabic_text}»")
        if item.translation_text:
            attr = f" (Translator: {item.translator_attribution})" if item.translator_attribution else ""
            lines.append(f"Text/Translation{attr}: {item.translation_text}")
    lines.append("=== END EVIDENCE ===")
    lines.append(
        f"\nWrite a concise, accurate explanation in {lang_map[packet.detected_language]} "
        "using ONLY the evidence above. Cite every claim with its [ID] tag. "
        "Do NOT retype full Arabic verses (canonical cards are already shown to the user)."
    )
    return "\n".join(lines)


class AnsweringEngine:
    """Orchestrates retrieval, evidence packet creation, LLM synthesis, and mandatory verification."""

    def __init__(
        self,
        retriever: HybridRetrievalEngine,
        verifier: EvidenceIntegrityEngine,
        backend: InferenceBackend,
        gen_config: GenerationConfig | None = None,
    ) -> None:
        self.retriever = retriever
        self.verifier = verifier
        self.backend = backend
        self.gen_config = gen_config or GenerationConfig()

    def answer(self, query: str, top_k: int = 3) -> AnswerResult:
        t0 = time.perf_counter()

        # Steps 1-5: Language/subject detection, hybrid retrieval, reranking, Evidence Packet
        packet = self.retriever.retrieve(query, top_k=top_k)

        # Pre-generation Abstention Gate (LLM is never invited to hallucinate when evidence is missing)
        if not packet.has_sufficient_evidence:
            abstention_text = self.verifier.build_abstention_message(packet)
            report = self.verifier.verify(abstention_text, packet)
            return AnswerResult(
                query=query,
                detected_language=packet.detected_language,
                answer_text=abstention_text,
                evidence_packet=packet,
                verification=report,
                model_name=self.backend.model_name,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # Step 6-7: Synthesize grounded explanation via modular local InferenceBackend
        user_prompt = format_evidence_packet_for_prompt(packet)
        inf_result = self.backend.generate(SYSTEM_PROMPT, user_prompt, self.gen_config)

        # Step 8: Mandatory independent Evidence Integrity Engine verification (cannot be bypassed)
        report = self.verifier.verify(inf_result.text, packet)
        final_text = inf_result.text

        # Deterministic safe auto-repair: ONLY when missing Hadith grading scholar attribution
        # is the SOLE error (zero fabricated citations, zero Quran text mismatches).
        if not report.passed:
            footnote = self.verifier.build_missing_hadith_grading_footnote(packet, report)
            if footnote:
                repaired = final_text.rstrip() + footnote
                recheck = self.verifier.verify(repaired, packet)
                if recheck.passed:
                    final_text = repaired
                    report = recheck

        if not report.passed:
            error_summary = "; ".join(i.message for i in report.issues if i.severity == "error")
            final_text = (
                "[VERIFICATION BLOCKED] The generated draft failed independent evidence integrity checks "
                f"and was withheld to prevent unverified religious claims.\nIssues: {error_summary}"
            )

        # Step 9: Return fully audited AnswerResult
        return AnswerResult(
            query=query,
            detected_language=packet.detected_language,
            answer_text=final_text,
            evidence_packet=packet,
            verification=report,
            model_name=inf_result.model_name,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            tokens_per_second=inf_result.decode_tps,
            peak_ram_gb=inf_result.peak_ram_gb,
        )
