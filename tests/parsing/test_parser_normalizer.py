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


# --- vitals: classified by value shape, not by field name -----------------------
# (pulse, blood_pressure) pairs shaped like a real export, where the two fields
# are swapped: "pulse" holds the blood pressure and "blood_pressure" the heart rate.
REAL_EXPORT_VITALS = [
    ("120/80", "72", "120/80", 120, 80, "72"),
    ("118/76", "68", "118/76", 118, 76, "68"),
    ("130/85", "80", "130/85", 130, 85, "80"),
    ("110/70", "64", "110/70", 110, 70, "64"),
    ("140/90", "110", "140/90", 140, 90, "110"),
    ("/", "", None, None, None, None),
    ("", "", None, None, None, None),
]


@pytest.mark.parametrize("pulse,bp,raw,sys_,dia,hr", REAL_EXPORT_VITALS)
def test_swapped_pulse_and_blood_pressure_are_classified_by_shape(pulse, bp, raw, sys_, dia, hr):
    exam = normalize_exam(_rec(pulse=pulse, blood_pressure=bp))
    assert exam.blood_pressure_raw == raw
    assert (exam.systolic, exam.diastolic) == (sys_, dia)
    assert exam.heart_rate == hr


def test_conventional_fields_still_work():
    exam = normalize_exam(_rec(blood_pressure="120/80", pulse="72"))
    assert (exam.blood_pressure_raw, exam.systolic, exam.diastolic) == ("120/80", 120, 80)
    assert exam.heart_rate == "72"


def test_explicit_heart_rate_wins_over_pulse():
    exam = normalize_exam(_rec(blood_pressure="120/80", heart_rate="80", pulse="72"))
    assert exam.heart_rate == "80"
    assert exam.systolic == 120


def test_heart_rate_only_exam_has_no_blood_pressure():
    exam = normalize_exam(_rec(blood_pressure="72", pulse="/"))
    assert exam.heart_rate == "72"
    assert exam.blood_pressure_raw is None
    assert exam.systolic is None and exam.diastolic is None


def test_numeric_json_values_are_accepted():
    exam = normalize_exam(_rec(pulse=72, blood_pressure="118/76"))
    assert exam.heart_rate == "72"
    assert exam.systolic == 118


def test_zero_heart_rate_is_missing():
    assert normalize_exam(_rec(pulse="0")).heart_rate is None


def test_raw_payload_keeps_original_vitals():
    exam = normalize_exam(_rec(pulse="120/80", blood_pressure="72"))
    assert exam.raw_payload["pulse"] == "120/80"
    assert exam.raw_payload["blood_pressure"] == "72"


@pytest.mark.parametrize("value", ["0", "0.0", " 0 ", 0, "", "/", None])
def test_zero_and_placeholders_are_missing_measurements(value):
    exam = normalize_exam(_rec(weight=value, height=value, bmi=value))
    assert exam.weight is None and exam.height is None and exam.bmi is None


def test_real_measurements_are_kept_as_given():
    exam = normalize_exam(_rec(weight="70.5", height="175", bmi="23.02"))
    assert (exam.weight, exam.height, exam.bmi) == ("70.5", "175", "23.02")
