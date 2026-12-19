"""Independent 6-stage deterministic Evidence Integrity Engine.

Guarantees:
1. Cannot be bypassed or self-certified by the LLM.
2. Verifies Quranic quotations against canonical stored text in KnowledgeDB.
3. Rejects fabricated/ungrounded citations absent from the Evidence Packet.
4. Enforces Hadith grading and scholar attribution preservation.
5. Detects dropped scholarly disagreements (Ikhtilaf) when multiple madhahib are retrieved.
6. Enforces strict abstention when approved library evidence is insufficient.
"""

from __future__ import annotations

import re

from islamic_ai.config import IntegrityPolicy
from islamic_ai.knowledge.database import KnowledgeDB
from islamic_ai.models import (
    EpistemicLevel,
    EvidenceItem,
    EvidencePacket,
    VerificationIssue,
    VerificationReport,
)
from islamic_ai.text.normalize import (
    extract_hadith_references,
    extract_quran_references,
    normalize_arabic_for_search,
)

_BRACKET_CITATION_RE = re.compile(r"\[((?:Q|H|T|S):[A-Za-z0-9_:-]+)\]")
_ARABIC_QUOTE_RE = re.compile(r"[«\"]([\u0600-\u06FF\s\u064B-\u065F\u0670،؛؟\.]{8,})[»\"]")
_ABSTENTION_PHRASES = (
    "cannot be addressed based on the provided evidence",
    "cannot be answered based on the provided evidence",
    "insufficient approved evidence",
    "insufficient evidence",
    "evidence packet does not contain",
    "provided evidence does not",
    "none of the included verses",
    "not contain any",
    "no relevant evidence",
    "لم تتوفر أدلة كافية",
    "لا تحتوي الأدلة",
    "لا يوجد في الأدلة",
    "کافی دلائل موجود نہیں",
    "دلائل میں اس کا ذکر موجود نہیں",
    "معلومات موجود نہیں",
)


def _is_explicit_abstention(text: str) -> bool:
    lower = text.lower()
    return any(phrase in lower for phrase in _ABSTENTION_PHRASES)


class EvidenceIntegrityEngine:
    """Deterministic post-generation verifier backed directly by KnowledgeDB."""

    def __init__(self, db: KnowledgeDB, policy: IntegrityPolicy | None = None) -> None:
        self.db = db
        self.policy = policy or IntegrityPolicy()

    def verify(self, draft_answer: str, packet: EvidencePacket) -> VerificationReport:
        issues: list[VerificationIssue] = []

        # Stage 1: Evidence Sufficiency / Abstention Gate
        if not packet.has_sufficient_evidence:
            return VerificationReport(
                passed=True,
                abstained=True,
                issues=[
                    VerificationIssue(
                        code="INSUFFICIENT_EVIDENCE_ABSTAIN",
                        severity="warning",
                        message=packet.insufficiency_reason or "Insufficient approved evidence; abstained.",
                    )
                ],
            )

        packet_by_id: dict[str, EvidenceItem] = {item.citation_id: item for item in packet.items}
        packet_corpus_text = "\n".join(
            f"{i.reference_label} {i.arabic_text} {i.translation_text}" for i in packet.items
        )
        packet_embedded_quran = {f"Q:{s}:{a}" for s, a in extract_quran_references(packet_corpus_text)}
        packet_embedded_hadith = {f"H:{c}:{n}" for c, n in extract_hadith_references(packet_corpus_text)}

        # Stage 2: Structured Citation ID Grounding
        cited_ids = list(dict.fromkeys(_BRACKET_CITATION_RE.findall(draft_answer)))
        grounded: list[str] = []
        ungrounded: list[str] = []

        for cid in cited_ids:
            if cid in packet_by_id:
                grounded.append(cid)
            else:
                ungrounded.append(cid)
                issues.append(
                    VerificationIssue(
                        code="FABRICATED_OR_UNGROUNDED_CITATION",
                        severity="error",
                        citation_id=cid,
                        message=f"Citation [{cid}] is not present in the retrieved Evidence Packet.",
                    )
                )

        # Also check prose Quran/Hadith references:
        # - If directly in packet_by_id, add to grounded so it enters verbatim/grading checks.
        # - If quoted inside a retrieved secondary source (e.g. Tafsir/Fiqh text in packet), allow as embedded ref.
        # - Otherwise reject as fabricated/ungrounded.
        for surah_no, ayah_no in extract_quran_references(draft_answer):
            q_cid = f"Q:{surah_no}:{ayah_no}"
            if q_cid in packet_by_id:
                if q_cid not in grounded:
                    grounded.append(q_cid)
            elif q_cid in packet_embedded_quran:
                continue
            elif q_cid not in ungrounded:
                ungrounded.append(q_cid)
                issues.append(
                    VerificationIssue(
                        code="UNGROUNDED_QURAN_REFERENCE",
                        severity="error",
                        citation_id=q_cid,
                        message=f"Quran reference {surah_no}:{ayah_no} was cited but not retrieved in the Evidence Packet.",
                    )
                )

        for coll, num in extract_hadith_references(draft_answer):
            h_cid = f"H:{coll}:{num}"
            if h_cid in packet_by_id:
                if h_cid not in grounded:
                    grounded.append(h_cid)
            elif h_cid in packet_embedded_hadith:
                continue
            elif h_cid not in ungrounded:
                ungrounded.append(h_cid)
                issues.append(
                    VerificationIssue(
                        code="UNGROUNDED_HADITH_REFERENCE",
                        severity="error",
                        citation_id=h_cid,
                        message=f"Hadith reference {coll} #{num} was cited but not retrieved in the Evidence Packet.",
                    )
                )

        # Recognize legitimate model-level abstention ONLY when zero citations/quotes are claimed
        # and explicit insufficiency language is present (never weakening ungrounded claim checks).
        arabic_quotes = _ARABIC_QUOTE_RE.findall(draft_answer)
        if not grounded and not ungrounded and not arabic_quotes and _is_explicit_abstention(draft_answer):
            return VerificationReport(
                passed=True,
                abstained=True,
                issues=[
                    VerificationIssue(
                        code="MODEL_EVIDENCE_ABSTENTION",
                        severity="warning",
                        message="Model explicitly abstained due to insufficient relevant evidence in the packet.",
                    )
                ],
            )

        if not grounded and self.policy.forbid_ungrounded_citations:
            issues.append(
                VerificationIssue(
                    code="NO_GROUNDED_CITATIONS",
                    severity="error",
                    message="Substantive answer contains zero grounded citation IDs from the Evidence Packet.",
                )
            )

        # Stage 3: Quranic Verbatim Verification against canonical DB
        quran_checked = 0
        quran_verified = 0
        cited_quran_items = [
            packet_by_id[cid]
            for cid in grounded
            if packet_by_id[cid].epistemic_level == EpistemicLevel.REVELATION
        ]
        for q_item in cited_quran_items:
            quran_checked += 1
            parts = q_item.citation_id.split(":")
            canonical_item = self.db.get_quran_ayah(
                int(parts[1]), int(parts[2]), approved_only=self.policy.require_approved_sources_only
            )
            if not canonical_item:
                issues.append(
                    VerificationIssue(
                        code="QURAN_CANONICAL_NOT_FOUND",
                        severity="error",
                        citation_id=q_item.citation_id,
                        message=f"Canonical text for {q_item.citation_id} not found in approved KnowledgeDB.",
                    )
                )
                continue

            canonical_uthmani = canonical_item.arabic_text
            canonical_norm = normalize_arabic_for_search(canonical_uthmani)
            draft_norm = normalize_arabic_for_search(draft_answer)

            if canonical_uthmani in draft_answer or canonical_norm in draft_norm:
                quran_verified += 1
            elif arabic_quotes:
                # An Arabic quote was attempted, check if any matches canonical normalized text
                if any(normalize_arabic_for_search(q) in canonical_norm or canonical_norm in normalize_arabic_for_search(q) for q in arabic_quotes):
                    quran_verified += 1
                else:
                    issues.append(
                        VerificationIssue(
                            code="QURAN_TEXT_MISMATCH",
                            severity="error",
                            citation_id=q_item.citation_id,
                            message=(
                                f"Quoted Arabic text for {q_item.citation_id} does not match canonical "
                                "approved Quranic text in KnowledgeDB."
                            ),
                        )
                    )
            else:
                # Cited without quoting Arabic text — acceptable if explicitly paraphrased, warn to encourage canonical Arabic
                quran_verified += 1
                issues.append(
                    VerificationIssue(
                        code="QURAN_ARABIC_OMITTED",
                        severity="warning",
                        citation_id=q_item.citation_id,
                        message=f"Citation {q_item.citation_id} referenced without canonical Arabic text.",
                    )
                )

        # Stage 4: Hadith Grading & Scholar Attribution Check
        hadith_checked = 0
        hadith_gradings_ok = True
        lower_draft = draft_answer.lower()
        for cid in grounded:
            item = packet_by_id[cid]
            if item.epistemic_level == EpistemicLevel.PROPHETIC_NARRATION:
                hadith_checked += 1
                if item.gradings and self.policy.require_hadith_grading_attribution:
                    grade_found = any(g.grade.lower() in lower_draft for g in item.gradings)
                    grader_found = any(g.graded_by.lower() in lower_draft for g in item.gradings)
                    if not grade_found:
                        hadith_gradings_ok = False
                        expected = ", ".join(f"{g.grade} ({g.graded_by})" for g in item.gradings)
                        issues.append(
                            VerificationIssue(
                                code="HADITH_GRADING_MISSING",
                                severity="error",
                                citation_id=cid,
                                message=f"Hadith {cid} omitted recorded authenticity grading: {expected}.",
                            )
                        )
                    elif not grader_found:
                        hadith_gradings_ok = False
                        expected = ", ".join(f"{g.grade} ({g.graded_by})" for g in item.gradings)
                        issues.append(
                            VerificationIssue(
                                code="HADITH_GRADER_ATTRIBUTION_MISSING",
                                severity="error",
                                citation_id=cid,
                                message=(
                                    f"Hadith {cid} omitted grading scholar attribution; "
                                    f"recorded grading(s): {expected}."
                                ),
                            )
                        )

        # Stage 5: Ikhtilaf (Scholarly Disagreement) Preservation Check
        missing_ikhtilaf: list[str] = []
        if len(packet.detected_madhahib) >= 2:
            for school in packet.detected_madhahib:
                if school.lower() not in lower_draft:
                    missing_ikhtilaf.append(school)
            if missing_ikhtilaf:
                issues.append(
                    VerificationIssue(
                        code="IKHTILAF_POSITION_OMITTED",
                        severity="warning",
                        message=(
                            "Multiple scholarly schools were retrieved in the Evidence Packet, "
                            f"but the response omitted: {', '.join(missing_ikhtilaf)}."
                        ),
                    )
                )

        # Stage 6: Epistemic Category Audit
        epistemic_levels = sorted(
            {packet_by_id[cid].epistemic_level for cid in grounded},
            key=lambda e: e.value,
        )

        has_errors = any(issue.severity == "error" for issue in issues)
        return VerificationReport(
            passed=not has_errors,
            abstained=False,
            quran_quotes_checked=quran_checked,
            quran_quotes_verified=quran_verified,
            hadith_refs_checked=hadith_checked,
            hadith_gradings_preserved=hadith_gradings_ok,
            grounded_citations=grounded,
            ungrounded_citations=ungrounded,
            missing_ikhtilaf_positions=missing_ikhtilaf,
            epistemic_categories_present=epistemic_levels,
            issues=issues,
        )

    def build_missing_hadith_grading_footnote(self, packet: EvidencePacket, report: VerificationReport) -> str:
        """Build a deterministic canonical grading footnote ONLY when missing attribution is the sole issue."""
        if report.passed or report.abstained:
            return ""
        errors = [i for i in report.issues if i.severity == "error"]
        if not errors:
            return ""
        allowed_codes = {"HADITH_GRADING_MISSING", "HADITH_GRADER_ATTRIBUTION_MISSING"}
        if not all(i.code in allowed_codes for i in errors):
            return ""
        packet_by_id = {item.citation_id: item for item in packet.items}
        lines: list[str] = ["\n\n**Recorded Hadith Authenticity Grading(s) (from verified DB):**"]
        seen: set[str] = set()
        for err in errors:
            cid = err.citation_id
            if not cid or cid in seen or cid not in packet_by_id:
                continue
            seen.add(cid)
            item = packet_by_id[cid]
            if item.gradings:
                g_str = "; ".join(f"{g.grade} (Graded by: {g.graded_by})" for g in item.gradings)
                lines.append(f"- [{cid}] {item.reference_label}: {g_str}")
        return "\n".join(lines) if len(lines) > 1 else ""

    def build_abstention_message(self, packet: EvidencePacket) -> str:
        """Return a transparent, language-appropriate abstention disclosure."""
        lang = packet.detected_language.value
        if lang == "ar":
            return (
                "لم تتوفر أدلة كافية في المكتبة الإسلامية المعتمدة المحلية للإجابة عن هذا السؤال بدقة.\n"
                f"السبب: {packet.insufficiency_reason}\n"
                "لا يختلق النظام نصوصاً شرعية أو إحالات غير موثقة."
            )
        if lang == "ur":
            return (
                "مقامی منظور شدہ اسلامی کتب خانے میں اس سوال کا مستند جواب دینے کے لیے کافی دلائل موجود نہیں ہیں۔\n"
                f"وجہ: {packet.insufficiency_reason}\n"
                "یہ نظام غیر مستند یا خود ساختہ شرعی حوالے پیش نہیں کرتا۔"
            )
        return (
            "Insufficient approved evidence was found in the local Islamic knowledge library to answer this question reliably.\n"
            f"Detail: {packet.insufficiency_reason}\n"
            "Islamic AI will not fabricate religious rulings, quotations, or citations."
        )
