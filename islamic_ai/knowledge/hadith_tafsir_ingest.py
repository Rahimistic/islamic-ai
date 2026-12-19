"""Phase 5 — Approval-gated, SHA-256 verified ingestion for Sahih al-Bukhari, Sahih Muslim, and Tafsir Ibn Kathir."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from islamic_ai.knowledge.database import KnowledgeDB
from islamic_ai.knowledge.quran_ingest import EXPECTED_AYAHS, sha256_file
from islamic_ai.models import ApprovalStatus, SourceCategory, SourceRecord
from islamic_ai.text.normalize import normalize_arabic_for_search, normalize_urdu_for_search

_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _clean_tafsir_text(raw: str) -> str:
    if not raw:
        return ""
    cleaned = _HTML_TAG_RE.sub(" ", raw)
    return re.sub(r"[ \t]+", " ", cleaned).strip()


def generate_phase5_manifest(
    hadith_dir: Path,
    tafsir_dir: Path,
    manifest_path: Path,
) -> dict[str, Any]:
    """Compute SHA-256 hashes and metadata manifest for Bukhari, Muslim, and Tafsir Ibn Kathir."""
    files = {
        "ara_bukhari": hadith_dir / "ara-bukhari.json",
        "eng_bukhari": hadith_dir / "eng-bukhari.json",
        "urd_bukhari": hadith_dir / "urd-bukhari.json",
        "ara_muslim": hadith_dir / "ara-muslim.json",
        "eng_muslim": hadith_dir / "eng-muslim.json",
        "urd_muslim": hadith_dir / "urd-muslim.json",
        "ar_tafsir_ibn_kathir": tafsir_dir / "ar-tafsir-ibn-kathir.json",
        "en_tafsir_ibn_kathir": tafsir_dir / "en-tafisr-ibn-kathir.json",
        "ur_tafsir_ibn_kathir": tafsir_dir / "ur-tafseer-ibn-e-kaseer.json",
    }
    for k, p in files.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing Phase 5 raw source ({k}): {p}")

    file_hashes = {k: sha256_file(p) for k, p in files.items()}

    manifest: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": {
            k: {"filename": p.name, "bytes": p.stat().st_size, "sha256": file_hashes[k]}
            for k, p in files.items()
        },
        "sources": {
            "hadith_sahih_bukhari": {
                "title_ar": "صحيح البخاري",
                "title_en": "Sahih al-Bukhari",
                "title_ur": "صحیح بخاری",
                "author": "Imam Muhammad ibn Ismail al-Bukhari",
                "category": SourceCategory.HADITH.value,
                "edition": "fawazahmed0/hadith-api (AR + EN + UR)",
                "license": "Open Hadith Dataset",
                "file_sha256": file_hashes["ara_bukhari"],
            },
            "hadith_sahih_muslim": {
                "title_ar": "صحيح مسلم",
                "title_en": "Sahih Muslim",
                "title_ur": "صحیح مسلم",
                "author": "Imam Muslim ibn al-Hajjaj al-Naysaburi",
                "category": SourceCategory.HADITH.value,
                "edition": "fawazahmed0/hadith-api (AR + EN + UR)",
                "license": "Open Hadith Dataset",
                "file_sha256": file_hashes["ara_muslim"],
            },
            "tafsir_ibn_kathir": {
                "title_ar": "تفسير القرآن العظيم — ابن كثير",
                "title_en": "Tafsir Ibn Kathir",
                "title_ur": "تفسیر ابن کثیر",
                "author": "Imam Isma'il ibn Umar ibn Kathir",
                "category": SourceCategory.TAFSIR.value,
                "edition": "spa5k/tafsir_api (AR + EN + UR, 114 Surahs)",
                "license": "Open Tafsir Dataset",
                "file_sha256": file_hashes["ar_tafsir_ibn_kathir"],
            },
        },
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def verify_phase5_approvals(manifest: dict[str, Any], approvals_path: Path) -> None:
    """Enforce explicit manual approval and SHA-256 verification before authoritative ingestion."""
    if not approvals_path.exists():
        raise PermissionError(f"Source approvals file missing: {approvals_path}")
    approvals = json.loads(approvals_path.read_text(encoding="utf-8")).get("sources", {})
    for sid, meta in manifest["sources"].items():
        entry = approvals.get(sid)
        if not entry or entry.get("approval_status") != ApprovalStatus.APPROVED.value:
            raise PermissionError(f"Source '{sid}' is NOT approved in {approvals_path}.")
        if entry.get("expected_file_sha256") != meta["file_sha256"]:
            raise ValueError(
                f"SHA-256 mismatch for '{sid}': expected {entry.get('expected_file_sha256')}, "
                f"got {meta['file_sha256']}"
            )


def _ingest_hadith_collection(
    db: KnowledgeDB,
    collection_id: str,
    source_id: str,
    collection_name_en: str,
    collection_name_ar: str,
    default_grader: str,
    ara_path: Path,
    eng_path: Path,
    urd_path: Path,
) -> int:
    ara = json.loads(ara_path.read_text(encoding="utf-8"))
    eng = json.loads(eng_path.read_text(encoding="utf-8"))
    urd = json.loads(urd_path.read_text(encoding="utf-8"))

    eng_sections = eng.get("metadata", {}).get("sections", {})
    ara_sections = ara.get("metadata", {}).get("sections", {})

    eng_by_num = {str(h.get("hadithnumber")): h for h in eng.get("hadiths", []) if h.get("text")}
    urd_by_num = {str(h.get("hadithnumber")): h for h in urd.get("hadiths", []) if h.get("text")}

    entry_rows: list[tuple[Any, ...]] = []
    grading_rows: list[tuple[str, str, str, str]] = []
    fts_rows: list[tuple[str, str, str, str]] = []
    seen_nums: set[str] = set()

    for h in ara.get("hadiths", []):
        num_str = str(h.get("hadithnumber", "")).strip()
        matn_ar = (h.get("text") or "").strip()
        if not num_str or not matn_ar or num_str in seen_nums:
            continue
        seen_nums.add(num_str)

        e_obj = eng_by_num.get(num_str, {})
        u_obj = urd_by_num.get(num_str, {})
        tr_en = (e_obj.get("text") or "").strip()
        tr_ur = (u_obj.get("text") or "").strip()

        ref = h.get("reference") or e_obj.get("reference") or {}
        book_no = str(ref.get("book", ""))
        book_name_en = str(eng_sections.get(book_no, "Introduction" if book_no == "0" else ""))
        book_name_ar = str(ara_sections.get(book_no, ""))

        hadith_id = f"{collection_id}_{num_str}"
        norm = " ".join(
            [
                normalize_arabic_for_search(matn_ar),
                tr_en.lower(),
                normalize_urdu_for_search(tr_ur),
                collection_name_en.lower(),
                book_name_en.lower(),
                num_str,
            ]
        ).strip()

        entry_rows.append(
            (
                hadith_id,
                source_id,
                collection_id,
                collection_name_en,
                collection_name_ar,
                book_no,
                book_name_en,
                book_name_ar,
                num_str,
                "",
                matn_ar,
                tr_en,
                tr_ur,
                norm,
            )
        )

        # Preserve explicit gradings from JSON if present; always include canonical Sahih attribution for Bukhari/Muslim
        json_grades = h.get("grades") or e_obj.get("grades") or []
        if json_grades:
            for g in json_grades:
                g_grade = str(g.get("grade", "")).strip()
                g_by = str(g.get("name", "")).strip() or default_grader
                if g_grade:
                    grading_rows.append((hadith_id, g_grade, g_by, ""))
        else:
            grading_rows.append((hadith_id, "Sahih", default_grader, "Canonical Sahih collection"))

        fts_rows.append((f"H:{collection_id}:{num_str}", "hadith", source_id, norm))

    with db.conn:
        db.conn.execute("DELETE FROM hadith_entries WHERE collection_id = ?", (collection_id,))
        db.conn.execute("DELETE FROM fts_knowledge WHERE entity_type = 'hadith' AND source_id = ?", (source_id,))
        db.conn.executemany(
            """
            INSERT INTO hadith_entries (
                hadith_id, source_id, collection_id, collection_name_en, collection_name_ar,
                book_no, book_name_en, book_name_ar, hadith_no_primary,
                sanad_ar, matn_ar, translation_en, translation_ur, text_search_norm
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            entry_rows,
        )
        db.conn.executemany(
            "INSERT INTO hadith_gradings (hadith_id, grade, graded_by, notes) VALUES (?, ?, ?, ?)",
            grading_rows,
        )
        db.conn.executemany(
            "INSERT INTO fts_knowledge (citation_id, entity_type, source_id, search_text) VALUES (?, ?, ?, ?)",
            fts_rows,
        )
    return len(entry_rows)


def _extract_surah_ayah_map(raw_json: dict[str, Any]) -> dict[tuple[int, int], str]:
    out: dict[tuple[int, int], str] = {}
    for surah_key, payload in raw_json.items():
        surah_no = int(surah_key)
        items = payload.get("ayahs", []) if isinstance(payload, dict) else payload
        for item in items:
            ayah_no = int(item.get("ayah", 0))
            txt = _clean_tafsir_text(str(item.get("text", "")))
            if ayah_no >= 1 and txt:
                out[(surah_no, ayah_no)] = txt
    return out


def _ingest_tafsir_ibn_kathir(db: KnowledgeDB, tafsir_dir: Path, source_id: str) -> int:
    ar_map = _extract_surah_ayah_map(json.loads((tafsir_dir / "ar-tafsir-ibn-kathir.json").read_text(encoding="utf-8")))
    en_map = _extract_surah_ayah_map(json.loads((tafsir_dir / "en-tafisr-ibn-kathir.json").read_text(encoding="utf-8")))
    ur_map = _extract_surah_ayah_map(json.loads((tafsir_dir / "ur-tafseer-ibn-e-kaseer.json").read_text(encoding="utf-8")))

    all_keys = sorted(set(ar_map.keys()) | set(en_map.keys()) | set(ur_map.keys()))
    rows: list[tuple[Any, ...]] = []
    fts_rows: list[tuple[str, str, str, str]] = []

    for surah_no, ayah_no in all_keys:
        t_ar = ar_map.get((surah_no, ayah_no), "")
        t_en = en_map.get((surah_no, ayah_no), "")
        t_ur = ur_map.get((surah_no, ayah_no), "")
        tid = f"ibnkathir_{surah_no}_{ayah_no}"
        # Keep FTS shadow text bounded to avoid oversized BM25 distortion on very long essays
        norm = " ".join(
            [
                normalize_arabic_for_search(t_ar[:3000]),
                t_en[:3000].lower(),
                normalize_urdu_for_search(t_ur[:3000]),
                f"{surah_no}:{ayah_no}",
            ]
        ).strip()
        rows.append((tid, source_id, surah_no, ayah_no, ayah_no, t_ar, t_en, t_ur, norm, "", ""))
        fts_rows.append((f"T:{tid}", "tafsir", source_id, norm))

    with db.conn:
        db.conn.execute("DELETE FROM tafsir_passages WHERE source_id = ?", (source_id,))
        db.conn.execute("DELETE FROM fts_knowledge WHERE entity_type = 'tafsir' AND source_id = ?", (source_id,))
        db.conn.executemany(
            """
            INSERT INTO tafsir_passages (
                tafsir_id, source_id, surah_no, ayah_start, ayah_end,
                text_ar, text_en, text_ur, text_search_norm, volume, page
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        db.conn.executemany(
            "INSERT INTO fts_knowledge (citation_id, entity_type, source_id, search_text) VALUES (?, ?, ?, ?)",
            fts_rows,
        )
    return len(rows)


def ingest_phase5_corpus(
    hadith_dir: Path,
    tafsir_dir: Path,
    manifest_path: Path,
    approvals_path: Path,
    db_path: Path,
) -> dict[str, Any]:
    """Ingest approved Sahih al-Bukhari, Sahih Muslim, and Tafsir Ibn Kathir without touching Quran tables."""
    manifest = generate_phase5_manifest(hadith_dir, tafsir_dir, manifest_path)
    verify_phase5_approvals(manifest, approvals_path)

    with KnowledgeDB(db_path) as db:
        for sid, meta in manifest["sources"].items():
            db.register_source(
                SourceRecord(
                    source_id=sid,
                    title_ar=meta["title_ar"],
                    title_en=meta["title_en"],
                    title_ur=meta["title_ur"],
                    author=meta["author"],
                    category=SourceCategory(meta["category"]),
                    edition=meta["edition"],
                    approval_status=ApprovalStatus.APPROVED,
                    license=meta["license"],
                    sha256_manifest=meta["file_sha256"],
                )
            )

        bukhari_count = _ingest_hadith_collection(
            db=db,
            collection_id="bukhari",
            source_id="hadith_sahih_bukhari",
            collection_name_en="Sahih al-Bukhari",
            collection_name_ar="صحيح البخاري",
            default_grader="Imam al-Bukhari",
            ara_path=hadith_dir / "ara-bukhari.json",
            eng_path=hadith_dir / "eng-bukhari.json",
            urd_path=hadith_dir / "urd-bukhari.json",
        )
        muslim_count = _ingest_hadith_collection(
            db=db,
            collection_id="muslim",
            source_id="hadith_sahih_muslim",
            collection_name_en="Sahih Muslim",
            collection_name_ar="صحيح مسلم",
            default_grader="Imam Muslim",
            ara_path=hadith_dir / "ara-muslim.json",
            eng_path=hadith_dir / "eng-muslim.json",
            urd_path=hadith_dir / "urd-muslim.json",
        )
        tafsir_count = _ingest_tafsir_ibn_kathir(
            db=db,
            tafsir_dir=tafsir_dir,
            source_id="tafsir_ibn_kathir",
        )

        # Mandatory post-ingest Quran SHA-256 integrity proof (must remain 6,236/6,236 untouched!)
        q_total, q_corrupted = db.verify_quran_integrity()
        if q_total != EXPECTED_AYAHS or q_corrupted:
            raise RuntimeError(f"Quran integrity check failed after Phase 5 ingest: {q_total}, corrupted={len(q_corrupted)}")

        return {
            "db_path": str(db_path),
            "quran_ayahs_intact": q_total,
            "bukhari_hadiths": bukhari_count,
            "muslim_hadiths": muslim_count,
            "tafsir_ibn_kathir_passages": tafsir_count,
            "db_stats": db.stats(),
        }
