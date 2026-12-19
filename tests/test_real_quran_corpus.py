"""Phase 2 — Real Data Validation against the authoritative 6,236-ayah Quran database."""

from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path

import pytest

from islamic_ai.config import AppConfig
from islamic_ai.knowledge.database import KnowledgeDB
from islamic_ai.knowledge.quran_ingest import (
    EXPECTED_AYAHS,
    EXPECTED_SURAHS,
    parse_tanzil_pipe_file,
    verify_source_approvals,
)
from islamic_ai.models import ApprovalStatus, ScholarlyChunk, SourceCategory, SourceRecord
from islamic_ai.retrieval.engine import HybridRetrievalEngine

CFG = AppConfig()
DB_PATH = CFG.paths.db_path
RAW_DIR = CFG.paths.data_dir / "raw" / "quran"
MANIFEST_PATH = CFG.paths.data_dir / "manifests" / "quran_manifest.json"
APPROVALS_PATH = CFG.paths.data_dir / "source_approvals.json"


pytestmark = pytest.mark.skipif(
    not DB_PATH.exists(),
    reason="Authoritative Quran DB not built yet.",
)


def test_all_114_surahs_and_6236_ayahs_present() -> None:
    with KnowledgeDB(DB_PATH, read_only=True) as db:
        surahs = db.conn.execute(
            "SELECT surah_no, COUNT(*) AS cnt FROM quran_ayahs GROUP BY surah_no ORDER BY surah_no"
        ).fetchall()
        assert len(surahs) == EXPECTED_SURAHS
        assert [r["surah_no"] for r in surahs] == list(range(1, 115))
        counts = {r["surah_no"]: r["cnt"] for r in surahs}
        assert sum(counts.values()) == EXPECTED_AYAHS
        assert counts[1] == 7
        assert counts[2] == 286
        assert counts[108] == 3
        assert counts[112] == 4
        assert counts[114] == 6


def test_exact_reference_lookups_and_read_only_protection() -> None:
    with KnowledgeDB(DB_PATH, read_only=True) as db:
        # 1:1 Bismillah
        a1 = db.get_quran_ayah(1, 1, preferred_lang="en")
        assert a1 is not None
        assert a1.citation_id == "Q:1:1"
        assert "بِسْمِ" in a1.arabic_text
        assert a1.translator_attribution == "Sahih International"

        # 2:255 Ayat al-Kursi in Urdu
        kursi = db.get_quran_ayah(2, 255, preferred_lang="ur")
        assert kursi is not None
        assert "ٱلْحَىُّ ٱلْقَيُّومُ" in kursi.arabic_text
        assert "زندہ" in kursi.translation_text
        assert kursi.translator_attribution == "Maulana Fateh Muhammad Jalandhari"

        # 114:6 Final ayah
        last = db.get_quran_ayah(114, 6, preferred_lang="en")
        assert last is not None
        assert "جinn" in last.translation_text.lower() or "jinn" in last.translation_text.lower()

        # Verify read-only mode blocks any write attempt (LLM/runtime cannot mutate Quran DB)
        with pytest.raises(sqlite3.OperationalError):
            db.conn.execute("UPDATE quran_ayahs SET text_uthmani = 'X' WHERE surah_no = 1 AND ayah_no = 1")


def test_byte_exact_original_uthmani_integrity_all_6236() -> None:
    raw_uthmani = parse_tanzil_pipe_file(RAW_DIR / "quran-uthmani.txt")
    assert len(raw_uthmani) == EXPECTED_AYAHS

    with KnowledgeDB(DB_PATH, read_only=True) as db:
        total, corrupted = db.verify_quran_integrity()
        assert total == EXPECTED_AYAHS
        assert corrupted == []

        rows = db.conn.execute(
            "SELECT surah_no, ayah_no, text_uthmani FROM quran_ayahs ORDER BY surah_no, ayah_no"
        ).fetchall()
        assert len(rows) == EXPECTED_AYAHS
        for r in rows:
            key = (r["surah_no"], r["ayah_no"])
            assert r["text_uthmani"] == raw_uthmani[key], f"Byte mismatch at {key}"


def test_translation_attribution_completeness_en_and_ur() -> None:
    with KnowledgeDB(DB_PATH, read_only=True) as db:
        en_rows = db.conn.execute(
            "SELECT COUNT(*) AS cnt, COUNT(DISTINCT translator_name) AS tr_cnt, MIN(translator_name) AS tr "
            "FROM quran_translations WHERE language = 'en' AND LENGTH(TRIM(text)) > 0"
        ).fetchone()
        ur_rows = db.conn.execute(
            "SELECT COUNT(*) AS cnt, COUNT(DISTINCT translator_name) AS tr_cnt, MIN(translator_name) AS tr "
            "FROM quran_translations WHERE language = 'ur' AND LENGTH(TRIM(text)) > 0"
        ).fetchone()
        assert en_rows["cnt"] == EXPECTED_AYAHS
        assert en_rows["tr_cnt"] == 1
        assert en_rows["tr"] == "Sahih International"
        assert ur_rows["cnt"] == EXPECTED_AYAHS
        assert ur_rows["tr_cnt"] == 1
        assert ur_rows["tr"] == "Maulana Fateh Muhammad Jalandhari"


def test_arabic_search_and_normalization_on_real_quran() -> None:
    with KnowledgeDB(DB_PATH, read_only=True) as db:
        # Undiacritized + normalized Alef query for Ayat al-Kursi (2:255)
        hits_kursi = db.search_fts("الله لا اله الا هو الحي القيوم", limit=10)
        assert any(h.citation_id == "Q:2:255" for h in hits_kursi[:3])

        # Normalized query for Surah Al-Kawthar 108:1 (أنا/انا + أعطيناك/اعطيناك)
        hits_kawthar = db.search_fts("انا اعطيناك الكوثر", limit=10)
        assert any(h.citation_id == "Q:108:1" for h in hits_kawthar[:3])

        # Diacritized query for fasting ayah 2:183
        hits_fast = db.search_fts("كُتِبَ عَلَيْكُمُ الصِّيَامُ", limit=10)
        assert any(h.citation_id == "Q:2:183" for h in hits_fast[:3])


def test_approval_gate_and_unapproved_source_exclusion(tmp_path: Path) -> None:
    # 1. Approval gate rejects unapproved or hash-mismatched manifest
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    bad_approvals = tmp_path / "bad_approvals.json"
    bad_approvals.write_text(
        json.dumps({"sources": {"quran_uthmani_tanzil": {"approval_status": "pending"}}}),
        encoding="utf-8",
    )
    with pytest.raises(PermissionError):
        verify_source_approvals(manifest, bad_approvals)

    # 2. Clone real DB to tmp_path and insert an unapproved pending source; verify strict exclusion
    cloned_db = tmp_path / "cloned_quran.db"
    shutil.copy2(DB_PATH, cloned_db)
    with KnowledgeDB(cloned_db) as db:
        db.register_source(
            SourceRecord(
                source_id="pending_unverified_tafsir",
                title_ar="تفسير غير معتمد",
                title_en="Unapproved Commentary",
                author="Unknown",
                category=SourceCategory.TAFSIR,
                approval_status=ApprovalStatus.PENDING,
            )
        )
        db.upsert_scholarly_chunk(
            ScholarlyChunk(
                chunk_id="pending_xyz_999",
                source_id="pending_unverified_tafsir",
                category=SourceCategory.TAFSIR,
                language="en",
                text_canonical="UniqueUnapprovedToken999 speculation about Ayat al-Kursi.",
            )
        )
        assert db.search_fts("UniqueUnapprovedToken999", approved_only=True) == []
        retriever = HybridRetrievalEngine(db=db)
        packet = retriever.retrieve("UniqueUnapprovedToken999")
        assert all(i.source_id != "pending_unverified_tafsir" for i in packet.items)
