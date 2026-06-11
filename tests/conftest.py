from __future__ import annotations

import json
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMINATIONS_DIR = REPO_ROOT / "examinations"


@pytest.fixture(scope="session")
def real_patient_file() -> Path:
    return EXAMINATIONS_DIR / "DR180001474.json"


@pytest.fixture(scope="session")
def real_patient_payload(real_patient_file: Path):
    return json.loads(real_patient_file.read_text(encoding="utf-8-sig"))


@pytest.fixture(scope="session")
def first_exam(real_patient_payload):
    return real_patient_payload[0]
