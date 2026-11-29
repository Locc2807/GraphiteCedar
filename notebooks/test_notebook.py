"""Execute the healthcare_rag_api_test.ipynb notebook cells and verify API calls."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import nbformat
import requests

sys.stdout.reconfigure(encoding="utf-8")

NOTEBOOK_PATH = Path(__file__).with_name("healthcare_rag_api_test.ipynb")
API_BASE_URL = "http://localhost:8000"


def exec_cell(source: str, globals_ns: dict, locals_ns: dict) -> None:
    """Execute a notebook cell source string in the given namespaces."""
    exec(source, globals_ns, locals_ns)  # noqa: S102


def main() -> int:
    if not NOTEBOOK_PATH.exists():
        print(f"Notebook not found: {NOTEBOOK_PATH}")
        return 1

    print(f"Loading notebook: {NOTEBOOK_PATH}")
    nb = nbformat.read(NOTEBOOK_PATH, as_version=4)

    # Verify API is reachable first
    try:
        health = requests.get(f"{API_BASE_URL}/health", timeout=5)
        print(f"API health: {health.status_code} {health.json()}")
    except Exception as exc:
        print(f"API not reachable at {API_BASE_URL}: {exc}")
        return 1

    # Use a single namespace so variables defined in one cell are visible in the next.
    namespace = {"requests": requests, "json": json, "Path": Path}

    errors: list[str] = []
    cell_index = 0
    for cell in nb.cells:
        cell_index += 1
        if cell.cell_type != "code":
            continue
        source = cell.source.strip()
        if not source:
            continue
        print(f"\nCell {cell_index}...", end=" ", flush=True)
        try:
            exec_cell(source, namespace, namespace)
            print("OK")
        except Exception as exc:
            print(f"FAIL: {exc}")
            errors.append(f"Cell {cell_index}: {exc}")

    if errors:
        print("\n============================================================")
        print("FAILED cells:")
        for err in errors:
            print(f"  - {err}")
        return 1

    print("\n============================================================")
    print("All cells passed!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
