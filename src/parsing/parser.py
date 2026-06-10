from __future__ import annotations

import json
from typing import Any

from config.models import ParsedClinicalFile, ParsedExam


class ParserError(ValueError):
    pass


def parse_clinical_json(file_bytes: bytes, filename: str) -> ParsedClinicalFile:
    try:
        loaded = json.loads(file_bytes.decode("utf-8-sig"))
    except (
        Exception
    ) as exc:  # pragma: no cover - exact JSON error type is not useful here
        raise ParserError(f"invalid JSON in {filename}: {exc}") from exc

    if isinstance(loaded, dict):
        records: list[dict[str, Any]] = [loaded]
    elif isinstance(loaded, list) and all(isinstance(item, dict) for item in loaded):
        records = loaded
    else:
        raise ParserError(f"{filename}: root must be an object or array of objects")

    exams: list[ParsedExam] = []
    for index, record in enumerate(records):
        patient_ref_code = record.get("patient_ref_code")
        examination_ref_code = record.get("examination_ref_code")
        if not patient_ref_code:
            raise ParserError(f"{filename}:/[{index}]/patient_ref_code is required")
        if not examination_ref_code:
            raise ParserError(f"{filename}:/[{index}]/examination_ref_code is required")
        exams.append(
            ParsedExam(str(patient_ref_code), str(examination_ref_code), record)
        )

    return ParsedClinicalFile(filename=filename, raw_json=records, examinations=exams)
