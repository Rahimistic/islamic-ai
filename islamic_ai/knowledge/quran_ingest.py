"""Approval-gated, SHA-256 verified full Quran ingestion pipeline (Tanzil Uthmani + EN/UR)."""

from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from islamic_ai.knowledge.database import KnowledgeDB
from islamic_ai.models import ApprovalStatus, SourceCategory, SourceRecord
from islamic_ai.text.normalize import (
    normalize_arabic_for_search,
    normalize_urdu_for_search,
    sha256_text,
)

EXPECTED_SURAHS = 114
EXPECTED_AYAHS = 6236


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_tanzil_pipe_file(path: Path) -> dict[tuple[int, int], str]:
    """Parse Tanzil pipe-delimited 'surah|ayah|text' file without altering canonical text."""
    entries: dict[tuple[int, int], str] = {}
    raw_text = path.read_text(encoding="utf-8")
    for line in raw_text.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split("|", 2)
        if len(parts) != 3:
            continue
        surah_no, ayah_no, text = int(parts[0]), int(parts[1]), parts[2]
        entries[(surah_no, ayah_no)] = text
    return entries


def parse_tanzil_metadata(xml_path: Path) -> tuple[dict[int, dict[str, Any]], list[tuple[int, int, int]]]:
    """Parse Tanzil quran-data.xml for 114 Surahs and 30 Juz boundaries."""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    surahs: dict[int, dict[str, Any]] = {}
    for s in root.findall("./suras/sura"):
        idx = int(s.attrib["index"])
        surahs[idx] = {
            "surah_no": idx,
            "ayah_count": int(s.attrib["ayas"]),
            "name_ar": s.attrib["name"],
            "name_en": s.attrib["tname"],
            "english_meaning": s.attrib.get("ename", ""),
            "revelation_type": s.attrib["type"],  # Meccan / Medinan
        }

    juz_starts: list[tuple[int, int, int]] = []
    for j in root.findall("./juzs/juz"):
        juz_starts.append((int(j.attrib["index"]), int(j.attrib["sura"]), int(j.attrib["aya"])))
    juz_starts.sort(key=lambda x: (x[1], x[2]))
    return surahs, juz_starts


def resolve_juz(surah_no: int, ayah_no: int, juz_starts: list[tuple[int, int, int]]) -> int:
    current = 1
    for juz_idx, s_start, a_start in juz_starts:
        if (surah_no, ayah_no) >= (s_start, a_start):
            current = juz_idx
        else:
            break
    return current


def generate_quran_manifest(raw_dir: Path, manifest_path: Path) -> dict[str, Any]:
    """Verify raw Tanzil files and generate a cryptographic SHA-256 manifest."""
    required_files = {
        "quran_uthmani": raw_dir / "quran-uthmani.txt",
        "quran_simple_clean": raw_dir / "quran-simple-clean.txt",
        "quran_metadata": raw_dir / "quran-data.xml",
        "translation_en_sahih": raw_dir / "en.sahih.txt",
        "translation_ur_jalandhari": raw_dir / "ur.jalandhry.txt",
    }
    for key, p in required_files.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing required Quran source file ({key}): {p}")

    uthmani = parse_tanzil_pipe_file(required_files["quran_uthmani"])
    simple = parse_tanzil_pipe_file(required_files["quran_simple_clean"])
    en_tr = parse_tanzil_pipe_file(required_files["translation_en_sahih"])
    ur_tr = parse_tanzil_pipe_file(required_files["translation_ur_jalandhari"])
    surahs, _ = parse_tanzil_metadata(required_files["quran_metadata"])

    if len(surahs) != EXPECTED_SURAHS:
        raise ValueError(f"Expected {EXPECTED_SURAHS} Surahs, found {len(surahs)}")
    for name, mapping in (
        ("uthmani", uthmani),
        ("simple-clean", simple),
        ("en.sahih", en_tr),
        ("ur.jalandhry", ur_tr),
    ):
        if len(mapping) != EXPECTED_AYAHS:
            raise ValueError(f"Expected {EXPECTED_AYAHS} ayahs in {name}, found {len(mapping)}")

    # Compute deterministic canonical Quran hash across all 6,236 Uthmani ayahs in order
    canonical_hasher = hashlib.sha256()
    for key in sorted(uthmani.keys()):
        canonical_hasher.update(f"{key[0]}:{key[1]}|{uthmani[key]}\n".encode("utf-8"))

    manifest: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "provider": "Tanzil.net (https://tanzil.net)",
        "surah_count": len(surahs),
        "ayah_count": len(uthmani),
        "canonical_uthmani_corpus_sha256": canonical_hasher.hexdigest(),
        "files": {
            key: {
                "filename": p.name,
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
            for key, p in required_files.items()
        },
        "sources": {
            "quran_uthmani_tanzil": {
                "title_ar": "القرآن الكريم (الرسم العثماني — تنزيل)",
                "title_en": "The Holy Quran (Tanzil Uthmani Script)",
                "title_ur": "قرآن مجید (رسم عثمانی — تنزیل)",
                "author": "Revelation",
                "edition": "Tanzil Uthmani v1.1 (verified)",
                "license": "CC-BY 3.0 (Tanzil Project)",
                "file_sha256": sha256_file(required_files["quran_uthmani"]),
            },
            "quran_tr_sahih_intl": {
                "title_ar": "ترجمة معاني القرآن الكريم — صحيح إنترناشونال",
                "title_en": "The Quran — Sahih International English Translation",
                "title_ur": "صحیح انٹرنیشنل انگریزی ترجمہ",
                "author": "Sahih International",
                "edition": "Tanzil Verified en.sahih",
                "license": "Tanzil Distribution",
                "file_sha256": sha256_file(required_files["translation_en_sahih"]),
            },
            "quran_tr_urdu_jalandhari": {
                "title_ar": "ترجمة معاني القرآن بالأردية — فتح محمد جالندھری",
                "title_en": "The Quran — Fateh Muhammad Jalandhari Urdu Translation",
                "title_ur": "قرآن مجید — ترجمہ مولانا فتح محمد جالندھری",
                "author": "Maulana Fateh Muhammad Jalandhari",
                "edition": "Tanzil Verified ur.jalandhry",
                "license": "Tanzil Distribution",
                "file_sha256": sha256_file(required_files["translation_ur_jalandhari"]),
            },
        },
    }

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def verify_source_approvals(manifest: dict[str, Any], approvals_path: Path) -> None:
    """Enforce explicit human approval + SHA-256 match before authoritative DB ingestion."""
    if not approvals_path.exists():
        raise PermissionError(
            f"Source approval registry missing: {approvals_path}. "
            "Automatic source approval is forbidden."
        )
    approvals = json.loads(approvals_path.read_text(encoding="utf-8"))
    approved_map = approvals.get("sources", {})

    for source_id, meta in manifest["sources"].items():
        entry = approved_map.get(source_id)
        if not entry or entry.get("approval_status") != ApprovalStatus.APPROVED.value:
            raise PermissionError(
                f"Source '{source_id}' is NOT approved in {approvals_path}. Ingestion aborted."
            )
        expected_sha = entry.get("expected_file_sha256", "")
        actual_sha = meta["file_sha256"]
        if expected_sha != actual_sha:
            raise ValueError(
                f"SHA-256 mismatch for approved source '{source_id}': "
                f"approval expects {expected_sha}, file has {actual_sha}."
            )


def ingest_verified_quran(
    raw_dir: Path,
    manifest_path: Path,
    approvals_path: Path,
    db_path: Path,
) -> dict[str, Any]:
    """Ingest all 114 Surahs and 6,236 ayahs + EN/UR translations into the authoritative DB."""
    manifest = generate_quran_manifest(raw_dir, manifest_path)
    verify_source_approvals(manifest, approvals_path)

    uthmani = parse_tanzil_pipe_file(raw_dir / "quran-uthmani.txt")
    simple = parse_tanzil_pipe_file(raw_dir / "quran-simple-clean.txt")
    en_tr = parse_tanzil_pipe_file(raw_dir / "en.sahih.txt")
    ur_tr = parse_tanzil_pipe_file(raw_dir / "ur.jalandhry.txt")
    surahs, juz_starts = parse_tanzil_metadata(raw_dir / "quran-data.xml")

    with KnowledgeDB(db_path) as db:
        # 1. Register approved sources
        for source_id, meta in manifest["sources"].items():
            db.register_source(
                SourceRecord(
                    source_id=source_id,
                    title_ar=meta["title_ar"],
                    title_en=meta["title_en"],
                    title_ur=meta["title_ur"],
                    author=meta["author"],
                    category=SourceCategory.QURAN,
                    edition=meta["edition"],
                    approval_status=ApprovalStatus.APPROVED,
                    license=meta["license"],
                    sha256_manifest=meta["file_sha256"],
                )
            )

        # 2. Batch-insert all 6,236 ayahs + 12,472 translations + FTS5 shadow index in one transaction
        ayah_rows: list[tuple[Any, ...]] = []
        tr_rows: list[tuple[Any, ...]] = []
        fts_rows: list[tuple[str, str, str, str]] = []

        for surah_no in range(1, EXPECTED_SURAHS + 1):
            s_meta = surahs[surah_no]
            for ayah_no in range(1, s_meta["ayah_count"] + 1):
                key = (surah_no, ayah_no)
                u_text = uthmani[key]
                s_text = simple[key]
                en_text = en_tr[key]
                ur_text = ur_tr[key]

                # Shadow normalized search text ONLY — canonical u_text/s_text stay untouched
                norm_ar = normalize_arabic_for_search(u_text)
                norm_simple = normalize_arabic_for_search(s_text)
                norm_surah = normalize_arabic_for_search(s_meta["name_ar"])
                norm_en = en_text.lower()
                norm_ur = normalize_urdu_for_search(ur_text)

                ayah_search_norm = f"{norm_ar} {norm_simple} {norm_surah} {s_meta['name_en'].lower()}".strip()
                combined_fts = f"{ayah_search_norm} {norm_en} {norm_ur}".strip()

                ayah_rows.append(
                    (
                        surah_no,
                        ayah_no,
                        s_meta["name_ar"],
                        s_meta["name_en"],
                        u_text,
                        s_text,
                        ayah_search_norm,
                        resolve_juz(surah_no, ayah_no, juz_starts),
                        s_meta["revelation_type"],
                        sha256_text(u_text),
                        "quran_uthmani_tanzil",
                    )
                )
                tr_rows.append(
                    (
                        surah_no,
                        ayah_no,
                        "en",
                        "Sahih International",
                        en_text,
                        norm_en,
                        "",
                        "quran_tr_sahih_intl",
                    )
                )
                tr_rows.append(
                    (
                        surah_no,
                        ayah_no,
                        "ur",
                        "Maulana Fateh Muhammad Jalandhari",
                        ur_text,
                        norm_ur,
                        "",
                        "quran_tr_urdu_jalandhari",
                    )
                )
                fts_rows.append((f"Q:{surah_no}:{ayah_no}", "quran", "quran_uthmani_tanzil", combined_fts))

        with db.conn:
            db.conn.execute("DELETE FROM quran_translations")
            db.conn.execute("DELETE FROM quran_ayahs")
            db.conn.execute("DELETE FROM fts_knowledge WHERE entity_type = 'quran'")
            db.conn.executemany(
                """
                INSERT INTO quran_ayahs (
                    surah_no, ayah_no, surah_name_ar, surah_name_en,
                    text_uthmani, text_imlaei, text_search_norm,
                    juz, revelation_type, sha256_hash, source_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ayah_rows,
            )
            db.conn.executemany(
                """
                INSERT INTO quran_translations (
                    surah_no, ayah_no, language, translator_name,
                    text, text_search_norm, footnotes, source_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                tr_rows,
            )
            db.conn.executemany(
                "INSERT INTO fts_knowledge (citation_id, entity_type, source_id, search_text) VALUES (?, ?, ?, ?)",
                fts_rows,
            )

        total_checked, corrupted = db.verify_quran_integrity()
        if total_checked != EXPECTED_AYAHS or corrupted:
            raise RuntimeError(f"Post-ingest integrity check failed: checked={total_checked}, corrupted={len(corrupted)}")

        return {
            "db_path": str(db_path),
            "surahs": EXPECTED_SURAHS,
            "ayahs_verified": total_checked,
            "translations_inserted": len(tr_rows),
            "canonical_corpus_sha256": manifest["canonical_uthmani_corpus_sha256"],
        }
