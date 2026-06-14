"""CLI entry point for batch ingestion of clinical examination JSON files.

Mirrors the POST /api/v1/clinical-files/ingest-directory route: every *.json
under the directory is forwarded to the Langflow ingest flow with the
``DocWriter`` component, so the Langflow ingestion graph (chunker / graph
mapper / embedder / entity detector) owns the write side.
"""
from __future__ import annotations

import sys
from pathlib import Path

from app.api import build_services
from config.config import get_settings


def main() -> None:
    settings = get_settings()
    if not settings.langflow_ingest_flow_id:
        raise SystemExit("LANGFLOW_INGEST_FLOW_ID must be set")

    directory = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(settings.examinations_dir)
    )
    if not directory.exists():
        raise SystemExit(f"EXAMINATIONS_DIR does not exist: {directory}")

    langflow_client = build_services(settings)[0]
    runs = []
    for filepath in sorted(directory.glob("*.json")):
        try:
            with open(filepath, "r", encoding="utf-8", errors="ignore") as fh:
                content = fh.read()
            result = langflow_client.run(
                settings.langflow_ingest_flow_id,
                input_value=filepath.name,
                tweaks={"DocWriter": {"file_data": content}},
            )
            runs.append(
                {
                    "filename": filepath.name,
                    "status": "success",
                    "session_id": result.session_id,
                }
            )
        except Exception as exc:  # noqa: BLE001 - CLI must keep going
            runs.append(
                {"filename": filepath.name, "status": "failed", "error": str(exc)}
            )

    succeeded = sum(1 for r in runs if r["status"] == "success")
    print(f"Ingested {succeeded}/{len(runs)} files from {directory}")
    if succeeded != len(runs):
        for r in runs:
            if r["status"] == "failed":
                print(f"  FAILED {r['filename']}: {r['error']}")


if __name__ == "__main__":
    main()
