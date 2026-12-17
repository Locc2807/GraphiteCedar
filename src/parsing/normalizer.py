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


def _coerce_image_links(value: Any) -> list[Any]:
    """Normalize image_links to a JSON-friendly list.

    Accepts: list, JSON-encoded string, None, or any other scalar that JSON
    serialization can convert. Empty/missing inputs collapse to an empty list.
    """
    if value is None or value == "":
        return []
    if isinstance(value, list):
        return [v for v in value if v not in (None, "")]
    if isinstance(value, str):
        try:
            import json
            parsed = json.loads(value)
            if isinstance(parsed, list):
                return [v for v in parsed if v not in (None, "")]
        except (ValueError, TypeError):
            return []
    return [value]


def normalize_exam(exam: dict[str, Any]) -> NormalizedExam:
    bp_raw, systolic, diastolic, heart_rate = _parse_vitals(exam)
    return NormalizedExam(
        patient_ref_code=str(exam["patient_ref_code"]),
        examination_ref_code=str(exam["examination_ref_code"]),
        date_of_examination=blank_to_none(exam.get("date_of_examination")),
        blood_pressure_raw=bp_raw,
        systolic=systolic,
        diastolic=diastolic,
        heart_rate=heart_rate,
        temperature=blank_to_none(exam.get("temperature")),
        breathing_rate=blank_to_none(exam.get("breathing_rate")),
        weight=_measurement(exam.get("weight")),
        height=_measurement(exam.get("height")),
        bmi=_measurement(exam.get("bmi")),
        raw_payload=exam,
    )


_BP_SHAPE = re.compile(r"(\d{2,3})\s*/\s*(\d{2,3})")
_INT_SHAPE = re.compile(r"\d{1,3}")


def _text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _is_missing(value: Any) -> bool:
    """True for None, blanks and placeholders such as "/" (nothing alphanumeric)."""
    return not any(ch.isalnum() for ch in _text(value))


def _measurement(value: Any) -> Any:
    """A body measurement; "", placeholders and zero all mean "not measured"."""
    if _is_missing(value):
        return None
    try:
        if float(_text(value)) == 0:
            return None
    except ValueError:
        pass
    return value


def _parse_vitals(
    exam: dict[str, Any],
) -> tuple[str | None, int | None, int | None, str | None]:
    """Return (blood_pressure_raw, systolic, diastolic, heart_rate).

    Sources label these inconsistently: ``pulse`` often carries "120/80" while
    ``blood_pressure`` carries "72". So the three fields (``blood_pressure``,
    ``pulse``, ``heart_rate``) are classified by the *shape* of the value:
    ``N/N`` is a blood pressure and a plain integer is a heart rate, whichever
    field it arrived in. Within a shape, the field that names it wins.
    """
    bp_field = exam.get("blood_pressure")
    pulse_field = exam.get("pulse")
    hr_field = exam.get("heart_rate")

    def first(fields: tuple[Any, ...], shape: re.Pattern[str]) -> re.Match[str] | None:
        for value in fields:
            match = shape.fullmatch(_text(value))
            if match:
                return match
        return None

    bp = first((bp_field, pulse_field, hr_field), _BP_SHAPE)
    hr = first((hr_field, pulse_field, bp_field), _INT_SHAPE)

    heart_rate = None
    if hr is not None and int(hr.group(0)) > 0:
        heart_rate = str(int(hr.group(0)))

    if bp is not None:
        return (f"{bp.group(1)}/{bp.group(2)}", int(bp.group(1)), int(bp.group(2)), heart_rate)

    # No N/N value anywhere: keep an unparseable blood_pressure as raw text only
    # (e.g. "high"); a bare integer was already taken as the heart rate above.
    raw = _text(bp_field)
    if _is_missing(raw) or _INT_SHAPE.fullmatch(raw):
        return (None, None, None, heart_rate)
    return (raw, None, None, heart_rate)


def normalize_bundle(parsed) -> NormalizedClinicalBundle:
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
                    date_of_examination=blank_to_none(
                        report.get("date_of_examination") or exam_date
                    ),
                    action_code=blank_to_none(report.get("action_code")),
                    action_name=blank_to_none(report.get("action_name")),
                    request=blank_to_none(report.get("request")),
                    summary=blank_to_none(report.get("summary")),
                    image_links=_coerce_image_links(report.get("image_links")),
                )
            )

        for panel in exam.get("test") or []:
            test_ref = str(panel["test_ref_code"])
            bundle.lab_panels.append(
                LabPanel(
                    test_ref_code=test_ref,
                    examination_ref_code=str(
                        panel.get("examination_ref_code") or exam_ref
                    ),
                    test_code=blank_to_none(panel.get("test_code")),
                    examination_code=blank_to_none(panel.get("examination_code")),
                    action_code=blank_to_none(panel.get("action_code")),
                    action_name=blank_to_none(panel.get("action_name")),
                )
            )
            for item in panel.get("test_items") or []:
                bundle.lab_items.append(
                    LabItem(
                        test_item_ref_code=str(item["test_item_ref_code"]),
                        test_ref_code=str(item.get("test_ref_code") or test_ref),
                        examination_ref_code=str(
                            panel.get("examination_ref_code") or exam_ref
                        ),
                        date_of_examination=exam_date,
                        action_code=blank_to_none(item.get("action_code")),
                        action_name=blank_to_none(item.get("action_name")),
                        canonical_name=str(
                            blank_to_none(item.get("action_name"))
                            or blank_to_none(item.get("action_code"))
                            or ""
                        ),
                        result=blank_to_none(item.get("results")),
                        unit=blank_to_none(item.get("unit")),
                        normal_value=blank_to_none(item.get("normal_value")),
                    )
                )

        for rx in exam.get("drugs") or []:
            drug_ref = str(rx["drug_ref_code"])
            bundle.prescriptions.append(
                Prescription(
                    drug_ref_code=drug_ref,
                    examination_ref_code=str(
                        rx.get("examination_ref_code") or exam_ref
                    ),
                    notes=blank_to_none(rx.get("notes")),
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
                        quantity=blank_to_none(item.get("quantity")),
                        uses=blank_to_none(item.get("uses")),
                    )
                )
    return bundle
