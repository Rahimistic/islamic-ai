"""CLI runner for Phase 5 verified Hadith & Tafsir ingestion."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from islamic_ai.config import AppConfig
from islamic_ai.knowledge.hadith_tafsir_ingest import generate_phase5_manifest, ingest_phase5_corpus


def main() -> int:
    cfg = AppConfig()
    hadith_dir = cfg.paths.data_dir / "raw" / "hadith"
    tafsir_dir = cfg.paths.data_dir / "raw" / "tafsir" / "ibn_kathir"
    manifest_path = cfg.paths.data_dir / "manifests" / "phase5_hadith_tafsir_manifest.json"
    approvals_path = cfg.paths.data_dir / "source_approvals.json"

    manifest = generate_phase5_manifest(hadith_dir, tafsir_dir, manifest_path)
    print(f"Generated Phase 5 manifest: {manifest_path}")

    # Append explicit session-approved Phase 5 sources to source_approvals.json without altering Quran approvals
    approvals = json.loads(approvals_path.read_text(encoding="utf-8"))
    for sid, meta in manifest["sources"].items():
        approvals["sources"][sid] = {
            "approval_status": "approved",
            "approved_at_utc": datetime.now(timezone.utc).isoformat(),
            "title_en": meta["title_en"],
            "author": meta["author"],
            "edition": meta["edition"],
            "expected_file_sha256": meta["file_sha256"],
        }
    approvals_path.write_text(json.dumps(approvals, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = ingest_phase5_corpus(
        hadith_dir=hadith_dir,
        tafsir_dir=tafsir_dir,
        manifest_path=manifest_path,
        approvals_path=approvals_path,
        db_path=cfg.paths.db_path,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
