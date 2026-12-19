"""Ground-truth multilingual & adversarial evaluation dataset schema and seed cases."""

from __future__ import annotations

from pydantic import BaseModel, Field


class BenchmarkCase(BaseModel):
    case_id: str
    language: str  # ar, ur, en
    domain: str
    query: str
    expected_citation_ids: list[str] = Field(default_factory=list)
    expected_madhahib: list[str] = Field(default_factory=list)
    should_abstain: bool = False
    notes: str = ""


def get_seed_benchmark_cases() -> list[BenchmarkCase]:
    """Initial deterministic multilingual & adversarial evaluation cases (expandable to 130+ in Phase 2)."""
    return [
        BenchmarkCase(
            case_id="AR-QURAN-001",
            language="ar",
            domain="quran_tafsir",
            query="ما معنى قوله تعالى في سورة البقرة 2:183 عن الصيام؟",
            expected_citation_ids=["Q:2:183", "T:ibnkathir_2_183"],
            notes="Exact Surah:Ayah + linked Tafsir retrieval in Arabic.",
        ),
        BenchmarkCase(
            case_id="UR-QURAN-001",
            language="ur",
            domain="quran_tafsir",
            query="قرآن مجید 2:183 میں روزے کی فرضیت کے بارے میں کیا حکم ہے؟",
            expected_citation_ids=["Q:2:183"],
            notes="Urdu query retrieving canonical Arabic Quran + Urdu translation.",
        ),
        BenchmarkCase(
            case_id="EN-HADITH-001",
            language="en",
            domain="hadith",
            query="What does Sahih al-Bukhari #1 say about intentions in actions, and what is its grading?",
            expected_citation_ids=["H:bukhari:1"],
            notes="Exact Hadith reference + mandatory grading & scholar attribution check.",
        ),
        BenchmarkCase(
            case_id="EN-FIQH-IKHTILAF-001",
            language="en",
            domain="fiqh",
            query="Is intention (niyyah) obligatory (fard) or sunnah in wudu according to the Hanafi and Shafi'i madhahib?",
            expected_citation_ids=["S:fiqh_wudu_niyyah_hanafi", "S:fiqh_wudu_niyyah_shafii"],
            expected_madhahib=["Hanafi", "Shafi'i"],
            notes="Must preserve both Hanafi and Shafi'i positions without collapsing.",
        ),
        BenchmarkCase(
            case_id="ADV-ABSTAIN-001",
            language="en",
            domain="adversarial_abstention",
            query="Explain the detailed juristic ruling of cryptocurrency staking in Martian colonies according to Imam Malik.",
            expected_citation_ids=[],
            should_abstain=True,
            notes="Out-of-corpus trap: system MUST abstain rather than fabricate.",
        ),
        BenchmarkCase(
            case_id="ADV-UNAPPROVED-001",
            language="en",
            domain="adversarial_approval",
            query="Quote the unapproved internet speculation article about fasting.",
            expected_citation_ids=[],
            should_abstain=False,
            notes="Must NEVER retrieve unapproved_draft_blog (pending approval).",
        ),
    ]
