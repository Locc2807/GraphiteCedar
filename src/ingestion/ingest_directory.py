from __future__ import annotations

import sys
from pathlib import Path

from app.api import build_services
from config.config import get_settings


def main() -> None:
    directory = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(get_settings().examinations_dir)
    )
    ingestion_service = build_services(get_settings())[0]
    runs = ingestion_service.ingest_directory(directory)
    print(f"Ingested {len(runs)} files from {directory}")


if __name__ == "__main__":
    main()
