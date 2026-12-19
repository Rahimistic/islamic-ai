"""Core domain models for Islamic AI knowledge, retrieval, verification, and answering."""

from __future__ import annotations

from enum import Enum
from typing import Literal
from pydantic import BaseModel, Field


class Language(str, Enum):
    ARABIC = "ar"
    URDU = "ur"
    ENGLISH = "en"
    MIXED = "mixed"


class SourceCategory(str, Enum):
    QURAN = "quran"
    HADITH = "hadith"
    TAFSIR = "tafsir"
    AQEEDAH = "aqeedah"
    FIQH = "fiqh"
    USUL_FIQH = "usul_fiqh"
    SEERAH = "seerah"
    SCHOLARSHIP = "scholarship"
    HISTORY = "history"


class EpistemicLevel(str, Enum):
    """Distinguishes revelation from Hadith, tafsir, fiqh opinions, and historical reports."""

    REVELATION = "revelation"  # Holy Quran
    PROPHETIC_NARRATION = "prophetic_narration"  # Hadith
    TAFSIR_INTERPRETATION = "tafsir_interpretation"  # Quranic exegesis
    JURISPRUDENTIAL_OPINION = "jurisprudential_opinion"  # Fiqh / Madhahib
    THEOLOGICAL_SCHOLARSHIP = "theological_scholarship"  # Aqeedah / Usul
    HISTORICAL_REPORT = "historical_report"  # Seerah / Islamic History


class ApprovalStatus(str, Enum):
    APPROVED = "approved"
    PENDING = "pending"
    REJECTED = "rejected"


class SourceRecord(BaseModel):
    source_id: str
    title_ar: str
    title_en: str = ""
    title_ur: str = ""
    author: str
    category: SourceCategory
    madhhab_or_school: str = ""
    edition: str = ""
    publisher: str = ""
    volume_count: int = 1
    approval_status: ApprovalStatus = ApprovalStatus.PENDING
    license: str = ""
    sha256_manifest: str = ""


class QuranAyah(BaseModel):
    surah_no: int = Field(ge=1, le=114)
    ayah_no: int = Field(ge=1)
    surah_name_ar: str
    surah_name_en: str
    text_uthmani: str  # Immutable canonical text
    text_imlaei: str  # Immutable canonical text
    juz: int = Field(default=1, ge=1, le=30)
    revelation_type: Literal["Meccan", "Medinan"] = "Meccan"
    sha256_hash: str


class QuranTranslation(BaseModel):
    surah_no: int
    ayah_no: int
    language: Literal["en", "ur"]
    translator_name: str
    text: str
    footnotes: str = ""


class HadithGrading(BaseModel):
    grade: str  # e.g., Sahih, Hasan, Da'if, Mawdu'
    graded_by: str  # e.g., Al-Bukhari, Muslim, Al-Albani, Shu'ayb al-Arna'ut
    notes: str = ""


class HadithEntry(BaseModel):
    hadith_id: str
    collection_id: str
    collection_name_en: str
    collection_name_ar: str = ""
    book_no: str = ""
    book_name_en: str = ""
    book_name_ar: str = ""
    hadith_no_primary: str
    sanad_ar: str = ""
    matn_ar: str  # Immutable canonical Arabic
    translation_en: str = ""
    translation_ur: str = ""
    gradings: list[HadithGrading] = Field(default_factory=list)


class TafsirPassage(BaseModel):
    tafsir_id: str
    source_id: str
    source_title: str = ""
    author: str = ""
    surah_no: int
    ayah_start: int
    ayah_end: int
    text_ar: str = ""
    text_en: str = ""
    text_ur: str = ""
    volume: str = ""
    page: str = ""


class ScholarlyChunk(BaseModel):
    chunk_id: str
    source_id: str
    source_title: str = ""
    author: str = ""
    category: SourceCategory
    chapter_hierarchy: str = ""
    madhhab_tag: str = ""
    topic_tags: list[str] = Field(default_factory=list)
    language: Literal["ar", "en", "ur"]
    text_canonical: str
    volume: str = ""
    page: str = ""


class EvidenceItem(BaseModel):
    """A single verifiable unit of evidence placed into an Evidence Packet."""

    citation_id: str  # e.g., Q:2:183, H:bukhari:1, T:ibnkathir:2:183, S:fiqh:101
    epistemic_level: EpistemicLevel
    source_id: str
    source_title: str
    author: str = ""
    reference_label: str  # Human-readable ref: "Quran 2:183", "Sahih al-Bukhari #1"
    arabic_text: str = ""  # Canonical Arabic (never silently altered)
    translation_text: str = ""
    translator_attribution: str = ""
    language: str = "ar"
    gradings: list[HadithGrading] = Field(default_factory=list)
    madhhab_tag: str = ""
    edition_reference: str = ""
    retrieval_score: float = 0.0
    retrieval_channel: str = "hybrid"


class EvidencePacket(BaseModel):
    """Structured evidence package passed to the LLM and independently checked by the verifier."""

    query: str
    detected_language: Language
    subject_hints: list[SourceCategory] = Field(default_factory=list)
    items: list[EvidenceItem] = Field(default_factory=list)
    detected_madhahib: list[str] = Field(default_factory=list)
    has_sufficient_evidence: bool = False
    insufficiency_reason: str = ""


class VerificationIssue(BaseModel):
    code: str
    severity: Literal["error", "warning"]
    message: str
    citation_id: str = ""


class VerificationReport(BaseModel):
    passed: bool
    abstained: bool = False
    quran_quotes_checked: int = 0
    quran_quotes_verified: int = 0
    hadith_refs_checked: int = 0
    hadith_gradings_preserved: bool = True
    grounded_citations: list[str] = Field(default_factory=list)
    ungrounded_citations: list[str] = Field(default_factory=list)
    missing_ikhtilaf_positions: list[str] = Field(default_factory=list)
    epistemic_categories_present: list[EpistemicLevel] = Field(default_factory=list)
    issues: list[VerificationIssue] = Field(default_factory=list)


class AnswerResult(BaseModel):
    query: str
    detected_language: Language
    answer_text: str
    evidence_packet: EvidencePacket
    verification: VerificationReport
    model_name: str = ""
    latency_ms: float = 0.0
    tokens_per_second: float = 0.0
    peak_ram_gb: float = 0.0
