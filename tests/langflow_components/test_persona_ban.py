"""Regression: banned persona phrases must never appear in prompts or code."""

from __future__ import annotations

import os
import re
import pytest

BANNED_PATTERNS = [
    "Graph RAG",
    "personalised.*chatbot",
    "cá nhân hoá chatbot",
]

# Directories to scan (skip .git, __pycache__, etc.)
# .omo/plans is intentionally excluded — plan docs contain meta-references
# describing the banned phrases (e.g. "do not use 'Graph RAG personalised chatbot'").
SCAN_DIRS = ["langflow", "src"]


@pytest.mark.parametrize("pattern", BANNED_PATTERNS)
def test_banned_patterns_absent(pattern):
    """No banned persona phrase in any source file."""
    matched = []
    for scan_dir in SCAN_DIRS:
        if not os.path.isdir(scan_dir):
            continue
        for root, dirs, files in os.walk(scan_dir):
            dirs[:] = [d for d in dirs if not d.startswith((".", "__"))]
            for f in files:
                if not any(f.endswith(ext) for ext in (".py", ".md", ".txt", ".yaml", ".yml", ".json")):
                    continue
                fp = os.path.join(root, f)
                try:
                    with open(fp, "r", encoding="utf-8") as fh:
                        for i, line in enumerate(fh, 1):
                            if re.search(pattern, line, re.IGNORECASE):
                                matched.append(f"{fp}:{i}: {line.rstrip()}")
                except Exception:
                    pass
    assert not matched, f"Found banned pattern {pattern!r}:\n" + "\n".join(matched)
