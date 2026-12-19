"""Phase 5 — Real-Data Validation for Sahih al-Bukhari, Sahih Muslim, and Tafsir Ibn Kathir."""

from __future__ import annotations

import pytest

from islamic_ai.config import AppConfig
from islamic_ai.integrity.verifier import EvidenceIntegrityEngine
from islamic_ai.knowledge.database import KnowledgeDB
from islamic_ai.retrieval.engine import HybridRetrievalEngine

CFG = AppConfig()
DB_PATH = CFG.paths.db_path

pytestmark = pytest.mark.skipif(
    not DB_PATH.exists(),
    reason="Authoritative DB not built yet.",
)


def test_phase5_counts_and_quran_still_intact() -> None:
    with KnowledgeDB(DB_PATH, read_only=True) as db:
        stats = db.stats()
        assert stats["quran_ayahs"] == 6236
        assert stats["quran_translations"] == 12472
        assert stats["hadith_entries"] >= 14000
        assert stats["tafsir_passages"] >= 6000
        total_q, corrupted = db.verify_quran_integrity()
        assert total_q == 6236
        assert corrupted == []


def test_bukhari_and_muslim_exact_lookups_and_gradings() -> None:
    with KnowledgeDB(DB_PATH, read_only=True) as db:
        b1_en = db.get_hadith("bukhari", "1", preferred_lang="en")
        assert b1_en is not None
        assert b1_en.citation_id == "H:bukhari:1"
        assert "النيات" in b1_en.arabic_text or "بِالنِّيَّاتِ" in b1_en.arabic_text
        assert "intent" in b1_en.translation_en.lower() if hasattr(b1_en, "translation_en") else "intent" in b1_en.translation_text.lower()
        assert any(g.grade == "Sahih" and "Bukhari" in g.graded_by for g in b1_en.gradings)

        b1_ur = db.get_hadith("bukhari", "1", preferred_lang="ur")
        assert b1_ur is not None
        assert len(b1_ur.translation_text) > 10

        # Check Sahih Muslim lookup (Hadith #8 or #1 or #9 depending on numbering)
        row = db.conn.execute(
            "SELECT hadith_no_primary FROM hadith_entries WHERE collection_id = 'muslim' AND LENGTH(translation_en) > 30 LIMIT 1"
        ).fetchone()
        assert row is not None
        m_item = db.get_hadith("muslim", row["hadith_no_primary"], preferred_lang="en")
        assert m_item is not None
        assert any(g.grade == "Sahih" and "Muslim" in g.graded_by for g in m_item.gradings)


def test_tafsir_ibn_kathir_114_surahs_and_ayah_linkage() -> None:
    with KnowledgeDB(DB_PATH, read_only=True) as db:
        surah_cnt = db.conn.execute(
            "SELECT COUNT(DISTINCT surah_no) FROM tafsir_passages WHERE source_id = 'tafsir_ibn_kathir'"
        ).fetchone()[0]
        assert surah_cnt == 114

        tafsirs_255 = db.get_tafsir_for_ayah(2, 255, preferred_lang="en")
        assert len(tafsirs_255) >= 1
        assert len(tafsirs_255[0].arabic_text) > 50
        assert len(tafsirs_255[0].translation_text) > 50

        tafsirs_ur = db.get_tafsir_for_ayah(2, 183, preferred_lang="ur")
        assert len(tafsirs_ur) >= 1
        assert len(tafsirs_ur[0].translation_text) > 20


def test_hybrid_retrieval_links_quran_tafsir_and_hadith_and_enforces_grading() -> None:
    with KnowledgeDB(DB_PATH, read_only=True) as db:
        retriever = HybridRetrievalEngine(db=db)
        verifier = EvidenceIntegrityEngine(db=db)

        # Exact Quran query should automatically retrieve BOTH the Quran ayah AND Tafsir Ibn Kathir
        pkt_q = retriever.retrieve("Explain Quran 2:183 with Tafsir Ibn Kathir", top_k=3)
        cids_q = {i.citation_id for i in pkt_q.items}
        assert "Q:2:183" in cids_q
        assert "T:ibnkathir_2_183" in cids_q

        # Exact Hadith query should retrieve Bukhari #1 and enforce Sahih + Imam al-Bukhari attribution
        pkt_h = retriever.retrieve("What is Sahih al-Bukhari #1?", top_k=3)
        assert any(i.citation_id == "H:bukhari:1" for i in pkt_h.items)

        good_draft = "[H:bukhari:1] Narrated in Sahih al-Bukhari #1 (Graded Sahih by Imam al-Bukhari): actions are judged by intentions."
        assert verifier.verify(good_draft, pkt_h).passed

        # Omitting scholar attribution must fail verification on real Bukhari data
        missing_grader = "[H:bukhari:1] Actions are judged by intentions."
        rep_fail = verifier.verify(missing_grader, pkt_h)
        assert not rep_fail.passed
        assert not rep_fail.hadith_gradings_preserved


def test_pre_generation_abstention_on_real_corpus_and_stream_interface() -> None:
    from islamic_ai.cli import _is_large_model
    from islamic_ai.inference.mock import GroundedMockBackend
    from islamic_ai.config import AppConfig

    with KnowledgeDB(DB_PATH, read_only=True) as db:
        retriever = HybridRetrievalEngine(db=db)
        # Out-of-corpus queries with accidental token matches ("Malik", etc.) must abstain pre-generation
        pkt_en = retriever.retrieve("What does Imam Malik say about cryptocurrency staking on Mars?", top_k=3)
        assert not pkt_en.has_sufficient_evidence
        pkt_ur = retriever.retrieve("مریخ پر کرپٹو کرنسی کی تجارت کے بارے میں امام ابو حنیفہ کا کیا قول ہے؟", top_k=3)
        assert not pkt_ur.has_sufficient_evidence

        # Genuine topical queries must still pass
        pkt_ok = retriever.retrieve("What does Allah say about fasting and righteousness?", top_k=3)
        assert pkt_ok.has_sufficient_evidence

    # Verify streaming interface emits text chunks
    seen: list[str] = []
    mock = GroundedMockBackend()
    res = mock.stream_generate("sys", "user", on_token=seen.append)
    assert "".join(seen) == res.text

    # Verify sequential RAM guard model size detection
    cfg = AppConfig()
    moe = cfg.paths.models_dir / "llm" / "Qwen3-30B-A3B-UD-IQ3_XXS.gguf"
    dense = cfg.paths.models_dir / "llm" / "Qwen3-8B-Q5_K_M.gguf"
    if moe.exists():
        assert _is_large_model(moe) is True
    if dense.exists():
        assert _is_large_model(dense) is False
