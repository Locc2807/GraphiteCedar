from __future__ import annotations

import json
from config.models import ParsedClinicalFile, ParsedExam
from parsing.adapter import adapt_clinical_json


class ParserError(ValueError):
    pass


def parse_clinical_json(
    file_bytes: bytes, filename: str, *, legacy: bool | None = None
) -> ParsedClinicalFile:
    """Parse clinical JSON bytes into a ``ParsedClinicalFile``.

    Parameters
    ----------
    file_bytes
        Raw file content (UTF-8, optional BOM).
    filename
        Source filename for error messages.
    legacy
        ``True``   — old ``DR*.json`` format (bare list/dict): passthrough.
        ``False``  — new ``test.json`` paginated envelope: adapter transforms
        each exam to canonical schema.
        ``None``   — auto-detect (default).
    """
    try:
        loaded = json.loads(file_bytes.decode("utf-8-sig"))
    except (
        Exception
    ) as exc:  # pragma: no cover - exact JSON error type is not useful here
        raise ParserError(f"invalid JSON in {filename}: {exc}") from exc

    # Route through the transparent adapter. When legacy=True the data
    # passes through unchanged; when legacy=False each exam is transformed.
    records = adapt_clinical_json(loaded, legacy=legacy)

    if not all(isinstance(item, dict) for item in records):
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
