"""CLI script to generate SHA-256 manifests and ingest approved Quran sources into the authoritative DB."""

from __future__ import annotations

import json
from pathlib import Path

from islamic_ai.config import AppConfig
from islamic_ai.knowledge.quran_ingest import generate_quran_manifest, ingest_verified_quran


def main() -> int:
    cfg = AppConfig()
    raw_dir = cfg.paths.data_dir / "raw" / "quran"
    manifest_path = cfg.paths.data_dir / "manifests" / "quran_manifest.json"
    approvals_path = cfg.paths.data_dir / "source_approvals.json"

    manifest = generate_quran_manifest(raw_dir, manifest_path)
    print(f"Manifest generated: {manifest_path}")
    print(f"Canonical Uthmani SHA-256: {manifest['canonical_uthmani_corpus_sha256']}")

    result = ingest_verified_quran(
        raw_dir=raw_dir,
        manifest_path=manifest_path,
        approvals_path=approvals_path,
        db_path=cfg.paths.db_path,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
