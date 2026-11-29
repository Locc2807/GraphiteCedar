"""Schema adapter for clinical examination JSON.

Acts as a transparent layer between the newer paginated API response format
(``test.json``) and the canonical format defined by
``schemas/clinical_json_schema.json`` (the older ``DR*.json`` files).

Usage
-----
Callers explicitly declare the format via the ``legacy`` flag:

- ``legacy=True``  → old format (``DR*.json``): passthrough, no transformation.
- ``legacy=False`` → new format (paginated ``test.json`` envelope): each
  exam in ``content_page`` is mapped field-by-field to the canonical schema.

When ``legacy=False`` the following field swaps happen:

+--------------------------+---------------------------+---------------------------------+
| New format field         | Canonical field           | Note                            |
+==========================+===========================+=================================+
| patient_record_code      | patient_ref_code          | Renamed                         |
+--------------------------+---------------------------+---------------------------------+
| examination_code         | examination_ref_code      | Primary key for the exam        |
+--------------------------+---------------------------+---------------------------------+
| pulse ("119/83")         | blood_pressure            | *Actually* blood pressure       |
+--------------------------+---------------------------+---------------------------------+
| blood_pressure ("80")    | heart_rate                | *Actually* heart rate           |
+--------------------------+---------------------------+---------------------------------+
| image_analyse_ref_code   | image_analyse_ref_code    | Preserved (CDHA business code)  |
+--------------------------+---------------------------+---------------------------------+
| images: [{link, ...}]    | image_links: [url, ...]   | Flatten to string list          |
+--------------------------+---------------------------+---------------------------------+
| test_items (absent)      | test_items: []            | New format lacks individual labs|
+--------------------------+---------------------------+---------------------------------+

Copied (now-populated):
  site_code — persisted to PG ``exams.site_code``.

Dropped (metadata for other systems, not relevant):
  can_edit, synchronizing, type, site_name,
  page_number, page_size, total_page, total_records.
"""

from __future__ import annotations

from typing import Any

# Pagination keys in the new format's root — never copied to canonical.
_PAGINATION_KEYS: frozenset[str] = frozenset(
    {"page_number", "page_size", "total_page", "total_records"}
)

# Metadata fields present on each new-format exam but not clinical.
# Explicitly dropped per PM direction.
_DROP_EXAM_FIELDS: frozenset[str] = frozenset(
    {
        "can_edit",
        "synchronizing",
        "type",
        "site_name",
    }
)


def _detect_legacy(data: Any) -> bool:
    """Auto-detect whether *data* is legacy (old) or new format.

    Heuristic
    ---------
    - Bare list at root → legacy (``DR*.json`` list of exams).
    - Dict with ``content_page`` key → new paginated API envelope.
    - Bare dict without ``content_page`` → legacy single-exam dict.
    """
    if isinstance(data, list):
        return True
    if isinstance(data, dict) and "content_page" in data:
        return False
    return True


def adapt_clinical_json(
    data: Any, *, legacy: bool | None = None
) -> list[dict[str, Any]]:
    """Convert *data* to a list of canonical examination dicts.

    Parameters
    ----------
    data
        The parsed JSON payload.
    legacy
        ``True``   — old ``DR*.json`` format (bare list or single dict):
                     passes through unchanged with a shallow copy.
        ``False``  — new ``test.json`` paginated envelope format
                     (``{content_page: [...]}``): each exam is mapped to the
                     canonical schema.
        ``None``   — auto-detect: bare list/dict → legacy,
                     dict with ``content_page`` → new format.
        Default is ``None`` (auto-detect).

    Returns
    -------
    list[dict[str, Any]]
        Always a new list of new dicts — callers can safely mutate.
    """
    resolved = legacy if legacy is not None else _detect_legacy(data)

    if resolved:
        return _passthrough(data)

    # New format: must be the paginated envelope
    if not isinstance(data, dict) or "content_page" not in data:
        raise ValueError(
            "Expected paginated envelope with 'content_page' key for "
            f"non-legacy format, got {type(data).__name__}"
        )
    records = data.get("content_page") or []
    if not isinstance(records, list):
        raise ValueError(
            "content_page must be a list of examination objects, "
            f"got {type(records).__name__}"
        )
    return [_adapt_exam(record) for record in records]


# ---------------------------------------------------------------------------
# Legacy passthrough
# ---------------------------------------------------------------------------


def _passthrough(data: Any) -> list[dict[str, Any]]:
    """Shallow-copy old-format data into a list of dicts."""
    if isinstance(data, list):
        return [dict(record) for record in data if isinstance(record, dict)]
    if isinstance(data, dict):
        return [dict(data)]
    raise ValueError(f"Expected dict or list, got {type(data).__name__}")


# ---------------------------------------------------------------------------
# New-format → canonical mapping
# ---------------------------------------------------------------------------


def _adapt_exam(record: dict[str, Any]) -> dict[str, Any]:
    """Map a single new-format examination to the canonical schema."""
    exam_code = record.get("examination_code")
    patient_record_code = record.get("patient_record_code")

    result: dict[str, Any] = {
        "patient_ref_code": str(patient_record_code) if patient_record_code else "",
        "examination_ref_code": str(exam_code) if exam_code else "",
    }

    # Direct-copy fields (same name in both formats)
    _copy_fields(
        record,
        result,
        [
            "bmi",
            "note",
            "address",
            "date_of_examination",
            "cause_of_examination",
            "pathological",
            "medical_history",
            "diagnose",
            "summary",
            "temperature",
            "breathing_rate",
            "weight",
            "height",
            "examined_by",
            "examined_by_name",
            "site_code",
        ],
    )

    # ── Vital-sign swap ──────────────────────────────────────────────
    # Per PM direction: the new format mislabels these fields.
    #   new "pulse" ("119/83")      → canonical blood_pressure (systolic/diastolic)
    #   new "blood_pressure" ("80") → canonical heart_rate
    result["blood_pressure"] = _safe_str(record.get("pulse"))
    result["heart_rate"] = _safe_str(record.get("blood_pressure"))

    # image_analyse: rename fields and flatten images to link strings
    result["image_analyse"] = [
        _adapt_image_analyse(ia, exam_code)
        for ia in (record.get("image_analyse") or [])
    ]

    # test (lab panels): test_items absent in new format — emit empty list
    result["test"] = [
        _adapt_test_panel(panel, exam_code) for panel in (record.get("test") or [])
    ]

    # drugs: structure-compatible; pass through
    result["drugs"] = [dict(rx) for rx in (record.get("drugs") or [])]

    return result


def _adapt_image_analyse(
    ia: dict[str, Any], parent_exam_code: str | None
) -> dict[str, Any]:
    """Map a new-format image_analyse entry to canonical schema."""
    # Preserve the original CDHA business code (image_analyse_ref_code),
    # not the system UUID (image_analyse_code).
    ref = ia.get("image_analyse_ref_code") or ia.get("image_analyse_code")
    result: dict[str, Any] = {
        "image_analyse_ref_code": str(ref) if ref else "",
    }

    # examination_ref_code: children in the new format carry old-style codes
    # (``HSKBNT...``) that do NOT match the parent's new-style
    # ``examination_ref_code``.  Always use the parent's code so foreign-key
    # constraints (`image_reports_examination_ref_code_fkey`) are satisfied.
    result["examination_ref_code"] = str(parent_exam_code) if parent_exam_code else ""

    # Direct-copy clinical fields
    _copy_fields(
        ia,
        result,
        ["date_of_examination", "action_code", "action_name", "request", "summary"],
    )

    # images: [{object_name, size, link, is_dir}] → image_links: [url, ...]
    # Only the link string matters — drop the rest (object_name, size, is_dir).
    images = ia.get("images") or []
    result["image_links"] = [
        img.get("link") for img in images if isinstance(img, dict) and img.get("link")
    ]

    return result


def _adapt_test_panel(
    panel: dict[str, Any], parent_exam_code: str | None
) -> dict[str, Any]:
    """Map a new-format test panel to canonical schema.

    The new format does NOT include ``test_items`` (individual lab results).
    We emit an empty ``test_items`` list so downstream code that checks
    ``panel.get("test_items")`` works correctly.
    """
    result: dict[str, Any] = {}

    # Fall back to test_code (always present) when test_ref_code is missing.
    ref = panel.get("test_ref_code") or panel.get("test_code")
    result["test_ref_code"] = str(ref) if ref else ""

    # examination_ref_code: always use parent, same reason as image_analyse.
    result["examination_ref_code"] = str(parent_exam_code) if parent_exam_code else ""

    _copy_fields(
        panel,
        result,
        ["test_code", "examination_code", "action_code", "action_name", "collect_date"],
    )

    result["test_items"] = []

    return result


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------


def _copy_fields(
    src: dict[str, Any],
    dst: dict[str, Any],
    fields: list[str],
) -> None:
    """Copy fields from *src* to *dst* only when present in *src*."""
    for key in fields:
        if key in src:
            dst[key] = src[key]


def _safe_str(value: Any) -> str | None:
    """Convert to str if non-None, preserving None."""
    if value is None:
        return None
    return str(value)
