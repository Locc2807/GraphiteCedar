from __future__ import annotations

import re
from typing import Any

from config.models import (
    DrugItem,
    ImageReport,
    LabItem,
    LabPanel,
    NormalizedClinicalBundle,
    NormalizedExam,
    Prescription,
)


_SUPERSCRIPTS = str.maketrans(
    {
        "⁰": "0",
        "¹": "1",
        "²": "2",
        "³": "3",
        "⁴": "4",
        "⁵": "5",
        "⁶": "6",
        "⁷": "7",
        "⁸": "8",
        "⁹": "9",
    }
)


def blank_to_none(value: Any) -> Any:
    if value == "":
        return None
    return value


def parse_number(value: Any) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, int | float):
        return float(value)
    text = str(value).strip().replace(",", ".").translate(_SUPERSCRIPTS)
    scientific = re.search(
        r"(-?\d+(?:\.\d+)?)\s*x\s*10\s*\^?\s*(-?\d+)", text, flags=re.IGNORECASE
    )
    if scientific:
        return round(float(scientific.group(1)) * (10 ** int(scientific.group(2))), 12)
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    return float(match.group(0)) if match else None


def parse_quantity(value: Any) -> float | None:
    return parse_number(value)


def _parse_blood_pressure(value: Any) -> tuple[str | None, int | None, int | None]:
    if value is None or value == "":
        return (None, None, None)
    raw = str(value).strip()
    match = re.fullmatch(r"\s*(\d{2,3})\s*/\s*(\d{2,3})\s*", raw)
    if not match:
        return (raw, None, None)
    return (raw, int(match.group(1)), int(match.group(2)))


def normalize_exam(exam: dict[str, Any]) -> NormalizedExam:
    bp_raw, systolic, diastolic = _parse_blood_pressure(exam.get("blood_pressure"))
    return NormalizedExam(
        patient_ref_code=str(exam["patient_ref_code"]),
        examination_ref_code=str(exam["examination_ref_code"]),
        date_of_examination=blank_to_none(exam.get("date_of_examination")),
        blood_pressure_raw=bp_raw,
        systolic=systolic,
        diastolic=diastolic,
        heart_rate_raw=blank_to_none(exam.get("heart_rate")),
        heart_rate_num=parse_number(exam.get("heart_rate")),
        temperature_raw=blank_to_none(exam.get("temperature")),
        temperature_num=parse_number(exam.get("temperature")),
        breathing_rate_raw=blank_to_none(exam.get("breathing_rate")),
        breathing_rate_num=parse_number(exam.get("breathing_rate")),
        weight_raw=blank_to_none(exam.get("weight")),
        weight_num=parse_number(exam.get("weight")),
        height_raw=blank_to_none(exam.get("height")),
        height_num=parse_number(exam.get("height")),
        bmi_raw=blank_to_none(exam.get("bmi")),
        bmi_num=parse_number(exam.get("bmi")),
        raw_payload=exam,
    )


def normalize_bundle(parsed) -> NormalizedClinicalBundle:
    from .abnormal import detect_abnormal

    patient_ref_code = (
        parsed.examinations[0].patient_ref_code if parsed.examinations else ""
    )
    bundle = NormalizedClinicalBundle(patient_ref_code=patient_ref_code)
    for parsed_exam in parsed.examinations:
        exam = parsed_exam.raw_payload
        normalized_exam = normalize_exam(exam)
        bundle.examinations.append(normalized_exam)
        exam_ref = normalized_exam.examination_ref_code
        exam_date = normalized_exam.date_of_examination
        patient_ref = normalized_exam.patient_ref_code

        for report in exam.get("image_analyse") or []:
            bundle.image_reports.append(
                ImageReport(
                    image_analyse_ref_code=str(report["image_analyse_ref_code"]),
                    examination_ref_code=str(
                        report.get("examination_ref_code") or exam_ref
                    ),
                    patient_ref_code=patient_ref,
                    date_of_examination=blank_to_none(
                        report.get("date_of_examination") or exam_date
                    ),
                    action_code=blank_to_none(report.get("action_code")),
                    action_name=blank_to_none(report.get("action_name")),
                    request=blank_to_none(report.get("request")),
                    summary=blank_to_none(report.get("summary")),
                    raw_payload=report,
                )
            )

        for panel in exam.get("test") or []:
            test_ref = str(panel["test_ref_code"])
            bundle.lab_panels.append(
                LabPanel(
                    test_ref,
                    str(panel.get("examination_ref_code") or exam_ref),
                    patient_ref,
                    blank_to_none(panel.get("action_code")),
                    blank_to_none(panel.get("action_name")),
                    panel,
                )
            )
            for item in panel.get("test_items") or []:
                abnormal = detect_abnormal(
                    item.get("results"), item.get("normal_value")
                )
                bundle.lab_items.append(
                    LabItem(
                        test_item_ref_code=str(item["test_item_ref_code"]),
                        test_ref_code=str(item.get("test_ref_code") or test_ref),
                        examination_ref_code=str(
                            panel.get("examination_ref_code") or exam_ref
                        ),
                        patient_ref_code=patient_ref,
                        date_of_examination=exam_date,
                        action_code=blank_to_none(item.get("action_code")),
                        action_name=blank_to_none(item.get("action_name")),
                        canonical_name=str(
                            blank_to_none(item.get("action_name"))
                            or blank_to_none(item.get("action_code"))
                            or ""
                        ),
                        result_raw=blank_to_none(item.get("results")),
                        result_num=parse_number(item.get("results")),
                        unit=blank_to_none(item.get("unit")),
                        normal_value_raw=blank_to_none(item.get("normal_value")),
                        abnormal_flag=abnormal.abnormal_flag,
                        abnormal_direction=abnormal.abnormal_direction,
                        abnormal_reason=abnormal.abnormal_reason,
                        raw_payload=item,
                    )
                )

        for rx in exam.get("drugs") or []:
            drug_ref = str(rx["drug_ref_code"])
            bundle.prescriptions.append(
                Prescription(
                    drug_ref,
                    str(rx.get("examination_ref_code") or exam_ref),
                    patient_ref,
                    blank_to_none(rx.get("notes")),
                    rx,
                )
            )
            for index, item in enumerate(rx.get("drug_items") or []):
                bundle.drug_items.append(
                    DrugItem(
                        drug_item_ref_code=str(item["drug_item_ref_code"]),
                        drug_ref_code=str(item.get("drug_ref_code") or drug_ref),
                        examination_ref_code=str(
                            rx.get("examination_ref_code") or exam_ref
                        ),
                        patient_ref_code=patient_ref,
                        item_order=index,
                        unit_code=blank_to_none(item.get("unit_code")),
                        unit_name=blank_to_none(item.get("unit_name")),
                        supplies_code=blank_to_none(item.get("supplies_code")),
                        supplies_name=blank_to_none(item.get("supplies_name")),
                        canonical_drug_name=str(
                            blank_to_none(item.get("supplies_name"))
                            or blank_to_none(item.get("supplies_code"))
                            or ""
                        ),
                        quantity_raw=blank_to_none(item.get("quantity")),
                        quantity_num=parse_quantity(item.get("quantity")),
                        uses=blank_to_none(item.get("uses")),
                        raw_payload=item,
                    )
                )
    return bundle
