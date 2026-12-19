"""SQLite 3 + FTS5 schema for the Islamic AI Knowledge Engine.

Design guarantees:
- Canonical Quranic Arabic and Hadith matn are stored separately from normalized FTS5 search indexes.
- Every Quran ayah stores a SHA-256 hash verified on load/integrity check.
- Every source carries an explicit manual approval_status ('approved', 'pending', 'rejected').
- Multiple Hadith gradings with scholar attribution are preserved in a 1-to-many table.
"""

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS sources (
    source_id TEXT PRIMARY KEY,
    title_ar TEXT NOT NULL,
    title_en TEXT NOT NULL DEFAULT '',
    title_ur TEXT NOT NULL DEFAULT '',
    author TEXT NOT NULL,
    category TEXT NOT NULL,
    madhhab_or_school TEXT NOT NULL DEFAULT '',
    edition TEXT NOT NULL DEFAULT '',
    publisher TEXT NOT NULL DEFAULT '',
    volume_count INTEGER NOT NULL DEFAULT 1,
    approval_status TEXT NOT NULL DEFAULT 'pending' CHECK (approval_status IN ('approved', 'pending', 'rejected')),
    license TEXT NOT NULL DEFAULT '',
    sha256_manifest TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS quran_ayahs (
    surah_no INTEGER NOT NULL,
    ayah_no INTEGER NOT NULL,
    surah_name_ar TEXT NOT NULL,
    surah_name_en TEXT NOT NULL,
    text_uthmani TEXT NOT NULL,
    text_imlaei TEXT NOT NULL,
    text_search_norm TEXT NOT NULL,
    juz INTEGER NOT NULL DEFAULT 1,
    revelation_type TEXT NOT NULL DEFAULT 'Meccan',
    sha256_hash TEXT NOT NULL,
    source_id TEXT NOT NULL REFERENCES sources(source_id),
    PRIMARY KEY (surah_no, ayah_no)
);

CREATE TABLE IF NOT EXISTS quran_translations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    surah_no INTEGER NOT NULL,
    ayah_no INTEGER NOT NULL,
    language TEXT NOT NULL CHECK (language IN ('en', 'ur')),
    translator_name TEXT NOT NULL,
    text TEXT NOT NULL,
    text_search_norm TEXT NOT NULL,
    footnotes TEXT NOT NULL DEFAULT '',
    source_id TEXT NOT NULL REFERENCES sources(source_id),
    FOREIGN KEY (surah_no, ayah_no) REFERENCES quran_ayahs(surah_no, ayah_no)
);

CREATE TABLE IF NOT EXISTS hadith_entries (
    hadith_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES sources(source_id),
    collection_id TEXT NOT NULL,
    collection_name_en TEXT NOT NULL,
    collection_name_ar TEXT NOT NULL DEFAULT '',
    book_no TEXT NOT NULL DEFAULT '',
    book_name_en TEXT NOT NULL DEFAULT '',
    book_name_ar TEXT NOT NULL DEFAULT '',
    hadith_no_primary TEXT NOT NULL,
    sanad_ar TEXT NOT NULL DEFAULT '',
    matn_ar TEXT NOT NULL,
    translation_en TEXT NOT NULL DEFAULT '',
    translation_ur TEXT NOT NULL DEFAULT '',
    text_search_norm TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS hadith_gradings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    hadith_id TEXT NOT NULL REFERENCES hadith_entries(hadith_id) ON DELETE CASCADE,
    grade TEXT NOT NULL,
    graded_by TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS tafsir_passages (
    tafsir_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES sources(source_id),
    surah_no INTEGER NOT NULL,
    ayah_start INTEGER NOT NULL,
    ayah_end INTEGER NOT NULL,
    text_ar TEXT NOT NULL DEFAULT '',
    text_en TEXT NOT NULL DEFAULT '',
    text_ur TEXT NOT NULL DEFAULT '',
    text_search_norm TEXT NOT NULL,
    volume TEXT NOT NULL DEFAULT '',
    page TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS scholarly_chunks (
    chunk_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES sources(source_id),
    category TEXT NOT NULL,
    chapter_hierarchy TEXT NOT NULL DEFAULT '',
    madhhab_tag TEXT NOT NULL DEFAULT '',
    topic_tags TEXT NOT NULL DEFAULT '',
    language TEXT NOT NULL CHECK (language IN ('ar', 'en', 'ur')),
    text_canonical TEXT NOT NULL,
    text_search_norm TEXT NOT NULL,
    volume TEXT NOT NULL DEFAULT '',
    page TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_hadith_coll_num ON hadith_entries(collection_id, hadith_no_primary);
CREATE INDEX IF NOT EXISTS idx_tafsir_surah_ayah ON tafsir_passages(surah_no, ayah_start, ayah_end);
CREATE INDEX IF NOT EXISTS idx_scholarly_cat ON scholarly_chunks(category, madhhab_tag);

-- Unified FTS5 shadow search table (normalized text ONLY; canonical text stays in relational tables)
CREATE VIRTUAL TABLE IF NOT EXISTS fts_knowledge USING fts5(
    citation_id UNINDEXED,
    entity_type UNINDEXED,
    source_id UNINDEXED,
    search_text,
    tokenize = 'unicode61 remove_diacritics 0'
);
"""
