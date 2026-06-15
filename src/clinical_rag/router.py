from __future__ import annotations

import re

from .models import RoutePlan

# ── Known lab/test entity names for entity extraction ──
_KNOWN_LAB_ENTITIES = [
    "HbA1c",
    "ALT",
    "AST",
    "GGT",
    "HBV",
    "glucose",
    "Creatinine",
    "Urea",
    "BUN",
    "WBC",
    "RBC",
    "Platelet",
    "Hemoglobin",
    "HDL",
    "LDL",
    "Triglyceride",
    "Bilirubin",
    "Albumin",
    "Protein",
    "Sodium",
    "Potassium",
    "CRP",
    "TSH",
    "FT4",
    "ALP",
    "LDH",
    "CK",
    "Amylase",
    "Lipase",
]

# ── Keyword sets per intent (used as deterministic fallback) ──
_LAB_KEYWORDS = [
    "hba1c",
    "xét nghiệm",
    "lab",
    "chỉ số",
    "men gan",
    "máu",
    "kết quả xét nghiệm",
    "chức năng gan",
    "chức năng thận",
    "mỡ máu",
    "đường huyết",
    "alt",
    "ast",
    "ggt",
]

_MEDICATION_KEYWORDS = [
    "thuốc",
    "đơn",
    "toa",
    "medication",
    "uống",
    "liều",
    "kê đơn",
    "bác sĩ kê",
    "điều trị",
    "dùng thuốc",
]

_MEMORY_KEYWORDS = [
    "cá nhân",
    "nhớ",
    "tôi thường",
    "phù hợp",
    "sở thích",
    "thói quen",
    "dị ứng",
    "tác dụng phụ",
]

_TIMELINE_KEYWORDS = [
    "tóm tắt",
    "tình trạng",
    "bệnh gan",
    "hình ảnh",
    "siêu âm",
    "fibroscan",
    "lịch sử",
    "khám",
    "bệnh án",
    "tiến triển",
    "theo dõi",
    "kết luận",
    "chẩn đoán",
    "bệnh sử",
]

# ── Time scope detection ──
_TIME_ALL_KEYWORDS = [
    "thời gian",
    "lịch sử",
    "các lần",
    "tất cả",
    "quá trình",
    "tiến triển",
    "theo dõi",
    "history",
    "all",
    "trend",
]

_TIME_LATEST_KEYWORDS = [
    "mới nhất",
    "gần đây",
    "vừa rồi",
    "hiện tại",
    "latest",
    "recent",
    "current",
    "gần nhất",
]


def _detect_time_scope(query: str) -> str:
    """Detect whether the query asks for all history or just the latest."""
    if any(token in query for token in _TIME_ALL_KEYWORDS):
        return "all"
    if any(token in query for token in _TIME_LATEST_KEYWORDS):
        return "latest"
    return "latest"  # default to latest


def _entities(query: str) -> list[str]:
    """Extract known lab/test entity names from the query."""
    return [name for name in _KNOWN_LAB_ENTITIES if name.lower() in query.lower()]


def _match_intent(query: str, keywords: list[str]) -> bool:
    """Return True if any keyword is found as a substring in the lowercase query."""
    return any(token in query for token in keywords)


def route_query(
    user_query: str,
    patient_ref_code: str | None = None,
    chat_context: list[dict] | None = None,
) -> RoutePlan:
    query = user_query.lower()
    entities = _entities(user_query)
    time_scope = _detect_time_scope(query)

    # --- Exact ref-code query: skip Neo4j/Qdrant, answer from PostgreSQL ---
    if re.match(r"^[A-Z]{2}\d{6,}$", user_query.strip()):
        return RoutePlan(
            "exact_ref",
            patient_ref_code,
            "latest",
            [user_query.strip()],
            False,
            False,
            False,
            ["encounter_overview"],
            "clinical_summary_prompt",
        )

    # --- Lab/test result queries ---
    if _match_intent(query, _LAB_KEYWORDS):
        return RoutePlan(
            "lab",
            patient_ref_code,
            time_scope,
            entities,
            True,   # use_neo4j for structured lab values
            False,  # use_qdrant (skip semantic; structured is primary)
            False,  # use_hyde (exact lab query)
            ["lab_panel", "lab_item_abnormal"],
            "lab_trend_prompt",
        )

    # --- Medication queries ---
    if _match_intent(query, _MEDICATION_KEYWORDS):
        return RoutePlan(
            "medication",
            patient_ref_code,
            time_scope,
            entities,
            True,
            False,
            False,
            ["prescription", "drug_item"],
            "medication_review_prompt",
        )

    # --- Personalization / memory queries ---
    if _match_intent(query, _MEMORY_KEYWORDS):
        return RoutePlan(
            "memory_personalized",
            patient_ref_code,
            "unspecified",
            entities,
            True,
            True,
            False,
            ["encounter_overview", "memory_fact"],
            "personalized_advice_prompt",
        )

    # --- Timeline / summary / imaging queries ---
    if _match_intent(query, _TIMELINE_KEYWORDS):
        return RoutePlan(
            "timeline",
            patient_ref_code,
            "all",
            entities or re.findall(r"[A-Za-z0-9]+", user_query),
            True,
            True,
            True,
            ["encounter_overview", "imaging_report", "condition_timeline"],
            "condition_timeline_prompt",
        )

    # --- Default: broad semantic query ---
    return RoutePlan(
        "general_rag",
        patient_ref_code,
        time_scope,
        entities,
        False,
        True,
        True,
        ["encounter_overview", "clinical_note"],
        "clinical_summary_prompt",
    )
