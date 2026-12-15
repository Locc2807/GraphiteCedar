"""CLI entry point for batch ingestion of clinical examination JSON files.

Uses the Python-direct IngestionService (parse -> normalize -> chunk ->
embed -> persist) instead of the deleted Langflow DocWriter flow.
"""
from __future__ import annotations

import sys
from pathlib import Path

from app.api import build_ingestion_service
from config.config import get_settings


def main() -> None:
    settings = get_settings()

    directory = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(settings.examinations_dir)
    )
    if not directory.exists():
        raise SystemExit(f"EXAMINATIONS_DIR does not exist: {directory}")

    service = build_ingestion_service(settings)
    runs = service.ingest_directory(directory)

    print(f"Ingested {len(runs)} files from {directory}")
    failed = [r for r in runs if r.get("status") == "failed"]
    if failed:
        for r in failed:
            filename = r.get("filename") or r.get("file_ref_code") or "?"
            print(f"  FAILED {filename}: {r.get('error', 'unknown error')}")
    partial = [r for r in runs if r.get("status") == "partial"]
    for r in partial:
        print(
            f"  PARTIAL {r.get('ingestion_run_ref_code')}: "
            f"failed steps {', '.join(r.get('failed_steps', []))} "
            "(retry: python -m ingestion.reconcile)"
        )
    if failed or partial:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
