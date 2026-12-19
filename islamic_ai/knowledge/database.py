"""Offline SQLite + FTS5 Knowledge Database with strict Quranic integrity checks."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

from islamic_ai.models import (
    ApprovalStatus,
    EpistemicLevel,
    EvidenceItem,
    HadithEntry,
    HadithGrading,
    QuranAyah,
    QuranTranslation,
    ScholarlyChunk,
    SourceCategory,
    SourceRecord,
    TafsirPassage,
)
from islamic_ai.text.normalize import (
    normalize_arabic_for_search,
    normalize_for_search,
    normalize_urdu_for_search,
    sha256_text,
)
from .schema import SCHEMA_SQL


_CATEGORY_TO_EPISTEMIC: dict[SourceCategory, EpistemicLevel] = {
    SourceCategory.QURAN: EpistemicLevel.REVELATION,
    SourceCategory.HADITH: EpistemicLevel.PROPHETIC_NARRATION,
    SourceCategory.TAFSIR: EpistemicLevel.TAFSIR_INTERPRETATION,
    SourceCategory.FIQH: EpistemicLevel.JURISPRUDENTIAL_OPINION,
    SourceCategory.USUL_FIQH: EpistemicLevel.THEOLOGICAL_SCHOLARSHIP,
    SourceCategory.AQEEDAH: EpistemicLevel.THEOLOGICAL_SCHOLARSHIP,
    SourceCategory.SCHOLARSHIP: EpistemicLevel.THEOLOGICAL_SCHOLARSHIP,
    SourceCategory.SEERAH: EpistemicLevel.HISTORICAL_REPORT,
    SourceCategory.HISTORY: EpistemicLevel.HISTORICAL_REPORT,
}


_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "what", "does", "about", "into", "according", "explain", "detailed", "ruling",
    "have", "has", "had", "not", "but", "can", "will", "should", "would", "how",
    "في", "من", "على", "عن", "إلى", "الى", "ما", "هل", "أن", "ان", "هذا", "هذه",
    "کا", "کی", "کے", "میں", "سے", "کو", "پر", "ہے", "ہیں", "تھا", "کیا", "اور",
}


def _fts5_safe_query(normalized_query: str) -> str:
    """Convert normalized query text into a safe FTS5 MATCH expression without stopwords."""
    tokens = [
        t for t in re.findall(r"[\w\u0600-\u06FF]+", normalized_query)
        if len(t) >= 2 and t not in _STOPWORDS
    ]
    if not tokens:
        return ""
    unique_tokens = list(dict.fromkeys(tokens))[:16]
    return " OR ".join(f'"{tok}"' for tok in unique_tokens)


class KnowledgeDB:
    """Manages canonical Islamic sources, shadow FTS5 search, and SHA-256 verification."""

    def __init__(self, db_path: str | Path, read_only: bool = False) -> None:
        self.db_path = Path(db_path)
        self.read_only = read_only
        if read_only and str(db_path) != ":memory:":
            uri = f"file:{self.db_path.resolve().as_posix()}?mode=ro"
            self.conn = sqlite3.connect(uri, uri=True)
            self.conn.row_factory = sqlite3.Row
            self.conn.execute("PRAGMA query_only = ON;")
        else:
            if str(db_path) != ":memory:":
                self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(str(db_path))
            self.conn.row_factory = sqlite3.Row
            self.conn.executescript(SCHEMA_SQL)

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> KnowledgeDB:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Source Registry (Manual approval only)
    # ------------------------------------------------------------------
    def register_source(self, source: SourceRecord) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO sources (
                source_id, title_ar, title_en, title_ur, author, category,
                madhhab_or_school, edition, publisher, volume_count,
                approval_status, license, sha256_manifest
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                source.source_id,
                source.title_ar,
                source.title_en,
                source.title_ur,
                source.author,
                source.category.value,
                source.madhhab_or_school,
                source.edition,
                source.publisher,
                source.volume_count,
                source.approval_status.value,
                source.license,
                source.sha256_manifest,
            ),
        )
        self.conn.commit()

    def is_source_approved(self, source_id: str) -> bool:
        row = self.conn.execute(
            "SELECT approval_status FROM sources WHERE source_id = ?", (source_id,)
        ).fetchone()
        return bool(row and row["approval_status"] == ApprovalStatus.APPROVED.value)

    # ------------------------------------------------------------------
    # Insertion Methods (Canonical + Shadow FTS5 Index)
    # ------------------------------------------------------------------
    def upsert_quran_ayah(self, ayah: QuranAyah, source_id: str) -> None:
        expected_hash = sha256_text(ayah.text_uthmani)
        if ayah.sha256_hash != expected_hash:
            raise ValueError(
                f"Quran integrity hash mismatch for {ayah.surah_no}:{ayah.ayah_no}: "
                f"expected {expected_hash}, got {ayah.sha256_hash}"
            )
        norm = " ".join(
            [
                normalize_arabic_for_search(ayah.text_uthmani),
                normalize_arabic_for_search(ayah.text_imlaei),
                normalize_arabic_for_search(ayah.surah_name_ar),
                ayah.surah_name_en.lower(),
            ]
        ).strip()
        self.conn.execute(
            """
            INSERT OR REPLACE INTO quran_ayahs (
                surah_no, ayah_no, surah_name_ar, surah_name_en,
                text_uthmani, text_imlaei, text_search_norm,
                juz, revelation_type, sha256_hash, source_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ayah.surah_no,
                ayah.ayah_no,
                ayah.surah_name_ar,
                ayah.surah_name_en,
                ayah.text_uthmani,
                ayah.text_imlaei,
                norm,
                ayah.juz,
                ayah.revelation_type,
                ayah.sha256_hash,
                source_id,
            ),
        )
        cid = f"Q:{ayah.surah_no}:{ayah.ayah_no}"
        self._upsert_fts(cid, "quran", source_id, norm)
        self.conn.commit()

    def add_quran_translation(self, tr: QuranTranslation, source_id: str) -> None:
        norm = (
            normalize_urdu_for_search(tr.text)
            if tr.language == "ur"
            else tr.text.lower().strip()
        )
        self.conn.execute(
            """
            INSERT INTO quran_translations (
                surah_no, ayah_no, language, translator_name,
                text, text_search_norm, footnotes, source_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                tr.surah_no,
                tr.ayah_no,
                tr.language,
                tr.translator_name,
                tr.text,
                norm,
                tr.footnotes,
                source_id,
            ),
        )
        cid = f"Q:{tr.surah_no}:{tr.ayah_no}"
        # Append translation terms to FTS row for cross-lingual full-text discovery
        existing = self.conn.execute(
            "SELECT search_text FROM fts_knowledge WHERE citation_id = ?", (cid,)
        ).fetchone()
        combined = f"{existing['search_text']} {norm}" if existing else norm
        self._upsert_fts(cid, "quran", source_id, combined)
        self.conn.commit()

    def upsert_hadith(self, entry: HadithEntry, source_id: str) -> None:
        norm = " ".join(
            [
                normalize_arabic_for_search(entry.matn_ar),
                entry.translation_en.lower(),
                normalize_urdu_for_search(entry.translation_ur),
                entry.collection_name_en.lower(),
                entry.book_name_en.lower(),
                entry.hadith_no_primary,
            ]
        ).strip()
        self.conn.execute(
            """
            INSERT OR REPLACE INTO hadith_entries (
                hadith_id, source_id, collection_id, collection_name_en, collection_name_ar,
                book_no, book_name_en, book_name_ar, hadith_no_primary,
                sanad_ar, matn_ar, translation_en, translation_ur, text_search_norm
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                entry.hadith_id,
                source_id,
                entry.collection_id.lower(),
                entry.collection_name_en,
                entry.collection_name_ar,
                entry.book_no,
                entry.book_name_en,
                entry.book_name_ar,
                entry.hadith_no_primary,
                entry.sanad_ar,
                entry.matn_ar,
                entry.translation_en,
                entry.translation_ur,
                norm,
            ),
        )
        self.conn.execute("DELETE FROM hadith_gradings WHERE hadith_id = ?", (entry.hadith_id,))
        for g in entry.gradings:
            self.conn.execute(
                "INSERT INTO hadith_gradings (hadith_id, grade, graded_by, notes) VALUES (?, ?, ?, ?)",
                (entry.hadith_id, g.grade, g.graded_by, g.notes),
            )
        cid = f"H:{entry.collection_id.lower()}:{entry.hadith_no_primary}"
        self._upsert_fts(cid, "hadith", source_id, norm)
        self.conn.commit()

    def upsert_tafsir(self, passage: TafsirPassage) -> None:
        norm = " ".join(
            [
                normalize_arabic_for_search(passage.text_ar),
                passage.text_en.lower(),
                normalize_urdu_for_search(passage.text_ur),
            ]
        ).strip()
        self.conn.execute(
            """
            INSERT OR REPLACE INTO tafsir_passages (
                tafsir_id, source_id, surah_no, ayah_start, ayah_end,
                text_ar, text_en, text_ur, text_search_norm, volume, page
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                passage.tafsir_id,
                passage.source_id,
                passage.surah_no,
                passage.ayah_start,
                passage.ayah_end,
                passage.text_ar,
                passage.text_en,
                passage.text_ur,
                norm,
                passage.volume,
                passage.page,
            ),
        )
        cid = f"T:{passage.tafsir_id}"
        self._upsert_fts(cid, "tafsir", passage.source_id, norm)
        self.conn.commit()

    def upsert_scholarly_chunk(self, chunk: ScholarlyChunk) -> None:
        norm = normalize_for_search(chunk.text_canonical, chunk.language)
        tags_str = ",".join(chunk.topic_tags)
        full_norm = f"{norm} {chunk.chapter_hierarchy.lower()} {chunk.madhhab_tag.lower()} {tags_str.lower()}".strip()
        self.conn.execute(
            """
            INSERT OR REPLACE INTO scholarly_chunks (
                chunk_id, source_id, category, chapter_hierarchy, madhhab_tag,
                topic_tags, language, text_canonical, text_search_norm, volume, page
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                chunk.chunk_id,
                chunk.source_id,
                chunk.category.value,
                chunk.chapter_hierarchy,
                chunk.madhhab_tag,
                tags_str,
                chunk.language,
                chunk.text_canonical,
                full_norm,
                chunk.volume,
                chunk.page,
            ),
        )
        cid = f"S:{chunk.chunk_id}"
        self._upsert_fts(cid, "scholarly", chunk.source_id, full_norm)
        self.conn.commit()

    def _upsert_fts(self, citation_id: str, entity_type: str, source_id: str, search_text: str) -> None:
        self.conn.execute("DELETE FROM fts_knowledge WHERE citation_id = ?", (citation_id,))
        self.conn.execute(
            "INSERT INTO fts_knowledge (citation_id, entity_type, source_id, search_text) VALUES (?, ?, ?, ?)",
            (citation_id, entity_type, source_id, search_text),
        )

    # ------------------------------------------------------------------
    # Integrity Verification
    # ------------------------------------------------------------------
    def verify_quran_integrity(self) -> tuple[int, list[str]]:
        """Verify SHA-256 checksums of all stored Quranic ayahs."""
        rows = self.conn.execute(
            "SELECT surah_no, ayah_no, text_uthmani, sha256_hash FROM quran_ayahs"
        ).fetchall()
        corrupted: list[str] = []
        for r in rows:
            actual = sha256_text(r["text_uthmani"])
            if actual != r["sha256_hash"]:
                corrupted.append(f"Q:{r['surah_no']}:{r['ayah_no']}")
        return len(rows), corrupted

    # ------------------------------------------------------------------
    # Exact Lookups & Evidence Materialization
    # ------------------------------------------------------------------
    def get_quran_ayah(
        self, surah_no: int, ayah_no: int, preferred_lang: str = "en", approved_only: bool = True
    ) -> EvidenceItem | None:
        approval_clause = "AND s.approval_status = 'approved'" if approved_only else ""
        row = self.conn.execute(
            f"""
            SELECT q.*, s.title_en, s.edition
            FROM quran_ayahs q
            JOIN sources s ON q.source_id = s.source_id
            WHERE q.surah_no = ? AND q.ayah_no = ? {approval_clause}
            """,
            (surah_no, ayah_no),
        ).fetchone()
        if not row:
            return None

        # Fetch preferred translation (fallback to English if Urdu unavailable, or vice versa)
        tr_lang = preferred_lang if preferred_lang in ("en", "ur") else "en"
        tr_row = self.conn.execute(
            f"""
            SELECT t.text, t.translator_name
            FROM quran_translations t
            JOIN sources s ON t.source_id = s.source_id
            WHERE t.surah_no = ? AND t.ayah_no = ? AND t.language = ? {approval_clause}
            LIMIT 1
            """,
            (surah_no, ayah_no, tr_lang),
        ).fetchone()
        if not tr_row:
            tr_row = self.conn.execute(
                f"""
                SELECT t.text, t.translator_name
                FROM quran_translations t
                JOIN sources s ON t.source_id = s.source_id
                WHERE t.surah_no = ? AND t.ayah_no = ? {approval_clause}
                LIMIT 1
                """,
                (surah_no, ayah_no),
            ).fetchone()

        return EvidenceItem(
            citation_id=f"Q:{surah_no}:{ayah_no}",
            epistemic_level=EpistemicLevel.REVELATION,
            source_id=row["source_id"],
            source_title=f"The Holy Quran — Surah {row['surah_name_en']} ({row['surah_name_ar']})",
            reference_label=f"Quran {surah_no}:{ayah_no}",
            arabic_text=row["text_uthmani"],
            translation_text=tr_row["text"] if tr_row else "",
            translator_attribution=tr_row["translator_name"] if tr_row else "",
            language="ar",
            edition_reference=row["edition"],
            retrieval_score=1.0,
            retrieval_channel="exact",
        )

    def get_hadith(
        self, collection_id: str, hadith_no: str, preferred_lang: str = "en", approved_only: bool = True
    ) -> EvidenceItem | None:
        approval_clause = "AND s.approval_status = 'approved'" if approved_only else ""
        row = self.conn.execute(
            f"""
            SELECT h.*, s.author, s.edition
            FROM hadith_entries h
            JOIN sources s ON h.source_id = s.source_id
            WHERE h.collection_id = ? AND h.hadith_no_primary = ? {approval_clause}
            LIMIT 1
            """,
            (collection_id.lower(), str(hadith_no)),
        ).fetchone()
        if not row:
            return None

        gradings = [
            HadithGrading(grade=g["grade"], graded_by=g["graded_by"], notes=g["notes"])
            for g in self.conn.execute(
                "SELECT grade, graded_by, notes FROM hadith_gradings WHERE hadith_id = ?",
                (row["hadith_id"],),
            ).fetchall()
        ]
        tr_text = row["translation_ur"] if (preferred_lang == "ur" and row["translation_ur"]) else row["translation_en"]

        return EvidenceItem(
            citation_id=f"H:{row['collection_id']}:{row['hadith_no_primary']}",
            epistemic_level=EpistemicLevel.PROPHETIC_NARRATION,
            source_id=row["source_id"],
            source_title=row["collection_name_en"],
            author=row["author"],
            reference_label=f"{row['collection_name_en']} #{row['hadith_no_primary']}",
            arabic_text=row["matn_ar"],
            translation_text=tr_text,
            language="ar",
            gradings=gradings,
            edition_reference=row["edition"],
            retrieval_score=1.0,
            retrieval_channel="exact",
        )

    def get_tafsir_for_ayah(
        self, surah_no: int, ayah_no: int, preferred_lang: str = "en", approved_only: bool = True
    ) -> list[EvidenceItem]:
        approval_clause = "AND s.approval_status = 'approved'" if approved_only else ""
        rows = self.conn.execute(
            f"""
            SELECT t.*, s.title_en, s.author, s.edition
            FROM tafsir_passages t
            JOIN sources s ON t.source_id = s.source_id
            WHERE t.surah_no = ? AND t.ayah_start <= ? AND t.ayah_end >= ? {approval_clause}
            """,
            (surah_no, ayah_no, ayah_no),
        ).fetchall()
        items: list[EvidenceItem] = []
        for r in rows:
            tr_text = r["text_ur"] if (preferred_lang == "ur" and r["text_ur"]) else r["text_en"]
            vol_page = f"Vol. {r['volume']}, p. {r['page']}".strip(", ") if (r["volume"] or r["page"]) else r["edition"]
            items.append(
                EvidenceItem(
                    citation_id=f"T:{r['tafsir_id']}",
                    epistemic_level=EpistemicLevel.TAFSIR_INTERPRETATION,
                    source_id=r["source_id"],
                    source_title=r["title_en"],
                    author=r["author"],
                    reference_label=f"{r['title_en']} on {r['surah_no']}:{r['ayah_start']}-{r['ayah_end']}",
                    arabic_text=r["text_ar"],
                    translation_text=tr_text,
                    language="ar",
                    edition_reference=vol_page,
                    retrieval_score=0.95,
                    retrieval_channel="exact",
                )
            )
        return items

    def get_by_citation_id(
        self, citation_id: str, preferred_lang: str = "en", approved_only: bool = True
    ) -> EvidenceItem | None:
        if citation_id.startswith("Q:"):
            parts = citation_id.split(":")
            if len(parts) == 3:
                return self.get_quran_ayah(int(parts[1]), int(parts[2]), preferred_lang, approved_only)
        elif citation_id.startswith("H:"):
            parts = citation_id.split(":", 2)
            if len(parts) == 3:
                return self.get_hadith(parts[1], parts[2], preferred_lang, approved_only)
        elif citation_id.startswith("T:"):
            tid = citation_id[2:]
            approval_clause = "AND s.approval_status = 'approved'" if approved_only else ""
            r = self.conn.execute(
                f"""
                SELECT t.*, s.title_en, s.author, s.edition
                FROM tafsir_passages t
                JOIN sources s ON t.source_id = s.source_id
                WHERE t.tafsir_id = ? {approval_clause}
                """,
                (tid,),
            ).fetchone()
            if r:
                tr_text = r["text_ur"] if (preferred_lang == "ur" and r["text_ur"]) else r["text_en"]
                vol_page = f"Vol. {r['volume']}, p. {r['page']}".strip(", ") if (r["volume"] or r["page"]) else r["edition"]
                return EvidenceItem(
                    citation_id=citation_id,
                    epistemic_level=EpistemicLevel.TAFSIR_INTERPRETATION,
                    source_id=r["source_id"],
                    source_title=r["title_en"],
                    author=r["author"],
                    reference_label=f"{r['title_en']} on {r['surah_no']}:{r['ayah_start']}-{r['ayah_end']}",
                    arabic_text=r["text_ar"],
                    translation_text=tr_text,
                    language="ar",
                    edition_reference=vol_page,
                )
        elif citation_id.startswith("S:"):
            cid = citation_id[2:]
            approval_clause = "AND s.approval_status = 'approved'" if approved_only else ""
            r = self.conn.execute(
                f"""
                SELECT c.*, s.title_en, s.author, s.edition
                FROM scholarly_chunks c
                JOIN sources s ON c.source_id = s.source_id
                WHERE c.chunk_id = ? {approval_clause}
                """,
                (cid,),
            ).fetchone()
            if r:
                cat = SourceCategory(r["category"])
                epistemic = _CATEGORY_TO_EPISTEMIC.get(cat, EpistemicLevel.THEOLOGICAL_SCHOLARSHIP)
                vol_page = f"Vol. {r['volume']}, p. {r['page']}".strip(", ") if (r["volume"] or r["page"]) else r["edition"]
                is_ar = r["language"] == "ar"
                return EvidenceItem(
                    citation_id=citation_id,
                    epistemic_level=epistemic,
                    source_id=r["source_id"],
                    source_title=r["title_en"],
                    author=r["author"],
                    reference_label=f"{r['title_en']} ({r['chapter_hierarchy'] or cat.value})",
                    arabic_text=r["text_canonical"] if is_ar else "",
                    translation_text="" if is_ar else r["text_canonical"],
                    language=r["language"],
                    madhhab_tag=r["madhhab_tag"],
                    edition_reference=vol_page,
                )
        return None

    # ------------------------------------------------------------------
    # Full-Text Search (SQLite FTS5 BM25)
    # ------------------------------------------------------------------
    def search_fts(
        self, query: str, limit: int = 20, preferred_lang: str = "en", approved_only: bool = True
    ) -> list[EvidenceItem]:
        norm_q = normalize_for_search(query)
        fts_expr = _fts5_safe_query(norm_q)
        if not fts_expr:
            return []

        approval_clause = "AND s.approval_status = 'approved'" if approved_only else ""
        rows = self.conn.execute(
            f"""
            SELECT f.citation_id, bm25(fts_knowledge) AS rank_score
            FROM fts_knowledge f
            JOIN sources s ON f.source_id = s.source_id
            WHERE fts_knowledge MATCH ? {approval_clause}
            ORDER BY rank_score
            LIMIT ?
            """,
            (fts_expr, limit),
        ).fetchall()

        results: list[EvidenceItem] = []
        for idx, r in enumerate(rows):
            item = self.get_by_citation_id(r["citation_id"], preferred_lang, approved_only)
            if item:
                # BM25 in SQLite is negative (more negative = better); map cleanly to (0, 1]
                item.retrieval_score = 1.0 / (1.0 + idx * 0.15)
                item.retrieval_channel = "fts5"
                results.append(item)
        return results

    def list_all_indexable_documents(self, approved_only: bool = True) -> list[tuple[str, str]]:
        """Return (citation_id, search_text) pairs for building the FAISS vector index."""
        approval_clause = "WHERE s.approval_status = 'approved'" if approved_only else ""
        rows = self.conn.execute(
            f"""
            SELECT f.citation_id, f.search_text
            FROM fts_knowledge f
            JOIN sources s ON f.source_id = s.source_id
            {approval_clause}
            """
        ).fetchall()
        return [(r["citation_id"], r["search_text"]) for r in rows]

    def stats(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for table in ("sources", "quran_ayahs", "quran_translations", "hadith_entries", "tafsir_passages", "scholarly_chunks"):
            counts[table] = int(self.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
        return counts
