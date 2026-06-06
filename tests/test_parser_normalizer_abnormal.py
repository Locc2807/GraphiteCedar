from __future__ import annotations

import json

import pytest

from clinical_rag.abnormal import detect_abnormal
from clinical_rag.normalizer import (
    normalize_bundle,
    normalize_exam,
    parse_number,
    parse_quantity,
)
from clinical_rag.parser import ParserError, parse_clinical_json


def test_parser_accepts_real_json_and_preserves_refs_and_unknown_fields(
    real_patient_file,
):
    parsed = parse_clinical_json(real_patient_file.read_bytes(), real_patient_file.name)

    assert parsed.filename == "DR180001474.json"
    assert len(parsed.examinations) == 13
    first = parsed.examinations[0]
    assert first.patient_ref_code == "DR180001474"
    assert first.examination_ref_code == "HSKBNT20260320083027343"
    assert first.raw_payload["patient_ref_code"] == first.patient_ref_code
    assert (
        first.raw_payload["image_analyse"][0]["image_analyse_ref_code"]
        == "CDHA202603200840194540"
    )


def test_parser_rejects_missing_required_refs():
    payload = json.dumps(
        [{"examination_ref_code": "HSK1", "date_of_examination": "2026-01-01"}]
    ).encode()
    with pytest.raises(ParserError, match="patient_ref_code"):
        parse_clinical_json(payload, "missing-patient.json")

    payload = json.dumps(
        [{"patient_ref_code": "DR1", "date_of_examination": "2026-01-01"}]
    ).encode()
    with pytest.raises(ParserError, match="examination_ref_code"):
        parse_clinical_json(payload, "missing-exam.json")


def test_parser_tolerates_single_object_optional_blanks_and_extra_fields():
    payload = {
        "patient_ref_code": "DRX",
        "examination_ref_code": "HSKX",
        "date_of_examination": "2026-01-01",
        "blood_pressure": "/",
        "extra_field": {"kept": True},
    }

    parsed = parse_clinical_json(json.dumps(payload).encode(), "single.json")
    assert len(parsed.examinations) == 1
    assert parsed.examinations[0].raw_payload["extra_field"] == {"kept": True}


def test_normalizer_handles_empty_values_blood_pressure_numbers_and_quantities(
    first_exam,
):
    normalized = normalize_exam(first_exam)

    assert normalized.temperature_num is None
    assert normalized.breathing_rate_num is None
    assert normalized.systolic == 135
    assert normalized.diastolic == 63
    assert parse_number("62%") == 62.0
    assert parse_number("       8.2 x 10² copies/ml") == 820.0
    assert parse_quantity("40.0") == 40.0

    malformed = dict(first_exam, blood_pressure="/")
    normalized_malformed = normalize_exam(malformed)
    assert normalized_malformed.blood_pressure_raw == "/"
    assert normalized_malformed.systolic is None
    assert normalized_malformed.diastolic is None


def test_normalize_bundle_preserves_nested_ref_codes(real_patient_file):
    parsed = parse_clinical_json(real_patient_file.read_bytes(), real_patient_file.name)
    bundle = normalize_bundle(parsed)

    assert bundle.patient_ref_code == "DR180001474"
    assert {exam.examination_ref_code for exam in bundle.examinations}
    assert any(
        panel.test_ref_code == "XNSH_XN20260320083847121" for panel in bundle.lab_panels
    )
    assert any(
        item.test_item_ref_code == "BH224_19EC9FE2-7937-499F-BD28-77DA38D18745"
        for item in bundle.lab_items
    )
    assert any(
        report.image_analyse_ref_code == "CDHA202603200840194540"
        for report in bundle.image_reports
    )
    assert any(
        rx.drug_ref_code == "DTBH20260320141240679" for rx in bundle.prescriptions
    )
    assert any(
        item.drug_item_ref_code == "E4851101-8D46-4C7B-9483-D2E24E059754"
        for item in bundle.drug_items
    )


@pytest.mark.parametrize(
    ("result", "normal", "flag", "direction"),
    [
        ("62%", "> 80%", True, "low"),
        ("0.65", "> 0.70", True, "low"),
        ("7.2", "3.9 - 6.4", True, "high"),
        ("285", "120 - 420", False, None),
        ("ÂM TÍNH", "ÂM TÍNH", False, None),
        ("DƯƠNG TÍNH", "ÂM TÍNH", True, "qualitative"),
        ("5.0", "", None, "unknown"),
    ],
)
def test_abnormal_detector_is_conservative(result, normal, flag, direction):
    detected = detect_abnormal(result, normal)
    assert detected.abnormal_flag is flag
    assert detected.abnormal_direction == direction
