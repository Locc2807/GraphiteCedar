#!/usr/bin/env python3
"""Simple heuristic checker for suspicious production mock shortcuts."""

from pathlib import Path
import sys

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
patterns = [
    "TODO mock",
    "fake clinical",
    "return []  # mock",
    "sample patient",
    "hardcoded response",
    "dummy qdrant",
    "dummy neo4j",
]
violations = []
for p in root.rglob("*.py"):
    if ".venv" in p.parts or "__pycache__" in p.parts:
        continue
    text = p.read_text(encoding="utf-8", errors="ignore")
    lower = text.lower()
    for pat in patterns:
        if pat.lower() in lower:
            violations.append((str(p), pat))
if violations:
    print("Suspicious mock shortcuts found:")
    for file, pat in violations:
        print(f"- {file}: {pat}")
    sys.exit(1)
print("No obvious mock shortcuts found")
