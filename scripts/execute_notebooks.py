"""Execute all notebooks by extracting and running code cells.

Usage: python scripts/execute_notebooks.py
"""
from __future__ import annotations

import io
import json
import sys
import traceback
from pathlib import Path

# Force UTF-8 for stdout/stderr so Unicode chars (✅, ❌, Vietnamese, etc.) don't crash
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from nbformat import read


REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"


def execute_code_cell(source: str, globals_dict: dict) -> tuple[bool, str]:
    """Execute a code cell and return (success, error_message)."""
    try:
        exec(source, globals_dict)
        return True, ""
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
        tb = traceback.format_exc()
        return False, f"{error_msg}\n{tb}"


def execute_notebook(path: Path) -> dict:
    """Execute a notebook and return status + errors."""
    print(f"\n{'='*60}")
    print(f"Executing: {path.name}")
    print(f"{'='*60}")
    
    with path.open("r", encoding="utf-8") as f:
        nb = read(f, as_version=4)
    
    errors = []
    globals_dict = {"__name__": "__main__"}
    
    for i, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        
        source = "".join(cell.source)
        if not source.strip():
            continue
        
        print(f"\n  Cell {i}...", end=" ")
        success, error_msg = execute_code_cell(source, globals_dict)
        
        if success:
            print("OK")
        else:
            print("FAILED")
            print(f"    Error: {error_msg[:200]}")
            errors.append({
                "cell_index": i,
                "cell_source": source[:200],
                "error": error_msg,
            })
    
    status = "passed" if not errors else "failed"
    print(f"\n{'='*60}")
    print(f"Result: {status.upper()}")
    print(f"{'='*60}")
    
    return {
        "file": path.name,
        "status": status,
        "errors": errors,
    }


def main():
    notebook_files = sorted(NOTEBOOKS_DIR.glob("*.ipynb"))
    print(f"Found {len(notebook_files)} notebooks")
    
    results = []
    for nb_file in notebook_files:
        result = execute_notebook(nb_file)
        results.append(result)
    
    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    
    passed = sum(1 for r in results if r["status"] == "passed")
    failed = sum(1 for r in results if r["status"] == "failed")
    
    print(f"Passed: {passed}/{len(results)}")
    print(f"Failed: {failed}/{len(results)}")
    
    for r in results:
        status = "PASS" if r["status"] == "passed" else "FAIL"
        print(f"  [{status}] {r['file']}")
    
    # Save detailed report
    report_path = REPO_ROOT / "notebooks_execution_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\nDetailed report saved to: {report_path}")
    
    if failed > 0:
        print("\nSome notebooks failed. Check the report for details.")
        return 1
    else:
        print("\nAll notebooks passed!")
        return 0


if __name__ == "__main__":
    exit(main())
