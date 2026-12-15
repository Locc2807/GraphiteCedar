"""Parser and normalizer behaviour (no external services)."""
from __future__ import annotations

import json

import pytest

from parsing.normalizer import normalize_bundle, normalize_exam
from parsing.parser import ParserError, parse_clinical_json


def _rec(**extra):
    return {"patient_ref_code": "P1", "examination_ref_code": "E1", **extra}


def test_object_and_array_roots_are_accepted():
    one = parse_clinical_json(json.dumps(_rec()).encode(), "a.json")
    many = parse_clinical_json(json.dumps([_rec(), _rec()]).encode(), "a.json")
    assert len(one.examinations) == 1
    assert len(many.examinations) == 2


def test_bom_is_tolerated():
    parsed = parse_clinical_json(b"\xef\xbb\xbf" + json.dumps(_rec()).encode(), "a")
    assert parsed.examinations[0].patient_ref_code == "P1"


@pytest.mark.parametrize(
    "payload",
    [b"not json", b'"a string"', b"[1, 2]", b"{}", b'{"patient_ref_code": "P1"}'],
)
def test_invalid_input_raises_parser_error(payload):
    with pytest.raises(ParserError):
        parse_clinical_json(payload, "bad.json")


def test_blood_pressure_is_split():
    exam = normalize_exam(_rec(blood_pressure="120/80"))
    assert (exam.systolic, exam.diastolic) == (120, 80)


def test_unparseable_blood_pressure_keeps_raw_only():
    exam = normalize_exam(_rec(blood_pressure="high"))
    assert exam.blood_pressure_raw == "high"
    assert exam.systolic is None and exam.diastolic is None


def test_blank_strings_become_none():
    exam = normalize_exam(_rec(weight="", height="170"))
    assert exam.weight is None
    assert exam.height == "170"


def test_bundle_takes_patient_from_first_exam():
    parsed = parse_clinical_json(json.dumps([_rec(), _rec()]).encode(), "a")
    bundle = normalize_bundle(parsed)
    assert bundle.patient_ref_code == "P1"
    assert len(bundle.examinations) == 2
