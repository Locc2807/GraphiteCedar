"""Split the large clinical_rag_api_test.ipynb into smaller focused notebooks.

Usage: python scripts/split_notebooks.py
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE = REPO_ROOT / "clinical_rag_api_test.ipynb"
TARGET_DIR = REPO_ROOT / "notebooks"

# Define notebook sections with (filename, title, cell_indices)
SECTIONS = [
    (
        "01_setup.ipynb",
        "01 — Setup & Configuration",
        [0, 1, 2, 3, 4, 5, 6, 7],  # title, imports, config, helpers
    ),
    (
        "02_health_checks.ipynb",
        "02 — Health & Readiness Checks",
        [8, 9, 10, 11],  # health header, healthz, ready header, readyz
    ),
    (
        "03_upload_and_ingest.ipynb",
        "03 — Upload & Ingestion",
        [12, 13, 14, 15, 16, 17],  # upload header, upload code, status header, status code, dir ingest header, dir ingest code
    ),
    (
        "04_chat_queries_vi.ipynb",
        "04 — Chat Queries (Vietnamese)",
        [18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31],  # chat header, helper, session, 6 vi queries
    ),
    (
        "05_chat_queries_en.ipynb",
        "05 — Chat Queries (English)",
        [32, 33, 34, 35, 36, 37, 38, 39],  # en header, 4 en queries
    ),
    (
        "06_flows_and_summary.ipynb",
        "06 — Flows & Summary",
        [40, 41, 42, 43, 44],  # flows header, flows code, summary header, summary code, how-to-run
    ),
]


def load_notebook(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_notebook(path: Path, data: dict) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
        f.write("\n")


def create_notebook(source_nb: dict, title: str, indices: list[int]) -> dict:
    cells = [source_nb["cells"][i] for i in indices]
    # Update first markdown cell title if it's a markdown cell
    if cells and cells[0]["cell_type"] == "markdown":
        lines = cells[0]["source"]
        # Replace the first line (title) with the new title
        if lines and lines[0].startswith("#"):
            lines[0] = f"# {title}\n"
        else:
            lines.insert(0, f"# {title}\n")
    
    return {
        "cells": cells,
        "metadata": source_nb.get("metadata", {}),
        "nbformat": source_nb.get("nbformat", 4),
        "nbformat_minor": source_nb.get("nbformat_minor", 5),
    }


def main() -> None:
    if not SOURCE.exists():
        print(f"Source notebook not found: {SOURCE}")
        return

    # Create target directory
    TARGET_DIR.mkdir(parents=True, exist_ok=True)

    source_nb = load_notebook(SOURCE)
    total_cells = len(source_nb["cells"])
    print(f"Source notebook has {total_cells} cells")

    # Validate indices
    all_indices = set()
    for _, _, indices in SECTIONS:
        for i in indices:
            if i >= total_cells:
                print(f"WARNING: index {i} out of range (total: {total_cells})")
            all_indices.add(i)

    # Create split notebooks
    for filename, title, indices in SECTIONS:
        target_path = TARGET_DIR / filename
        notebook = create_notebook(source_nb, title, indices)
        save_notebook(target_path, notebook)
        print(f"  Created {filename} ({len(indices)} cells)")

    print(f"\nAll notebooks created in {TARGET_DIR}")
    print(f"Total cells used: {len(all_indices)} / {total_cells}")

    # List files to remove
    files_to_remove = [
        REPO_ROOT / "clinical_rag_api_test.ipynb",
        REPO_ROOT / "test_api_notebook.py",
        REPO_ROOT / "test_notebook.py",
    ]

    print("\nFiles to remove:")
    for f in files_to_remove:
        if f.exists():
            print(f"  {f.name}")

    # Confirm and remove
    response = input("\nRemove old files? (y/n): ").strip().lower()
    if response == "y":
        for f in files_to_remove:
            if f.exists():
                if f.is_dir():
                    shutil.rmtree(f)
                else:
                    f.unlink()
                print(f"  Removed {f.name}")
        print("\nCleanup complete!")
    else:
        print("Cleanup skipped. Files remain:")
        for f in files_to_remove:
            if f.exists():
                print(f"  {f.name}")


if __name__ == "__main__":
    main()
