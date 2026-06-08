from __future__ import annotations

import re

from .models import RoutePlan


def _entities(query: str) -> list[str]:
    known = ["HbA1c", "ALT", "AST", "GGT", "HBV", "glucose"]
    return [name for name in known if name.lower() in query.lower()]


def route_query(
    user_query: str,
    patient_ref_code: str | None = None,
    chat_context: list[dict] | None = None,
) -> RoutePlan:
    query = user_query.lower()
    entities = _entities(user_query)
    if any(
        token in query
        for token in [
            "hba1c",
            "xét nghiệm",
            "lab",
            "chỉ số",
            "men gan",
            "alt",
            "ast",
            "ggt",
        ]
    ):
        return RoutePlan(
            "lab",
            patient_ref_code,
            "all" if "thời gian" in query else "latest",
            entities,
            True,
            False,
            False,
            ["lab_panel", "lab_item_abnormal"],
            "lab_trend_prompt",
        )
    if any(token in query for token in ["thuốc", "đơn", "toa", "medication"]):
        return RoutePlan(
            "medication",
            patient_ref_code,
            "latest",
            entities,
            True,
            False,
            False,
            ["prescription", "drug_item"],
            "medication_review_prompt",
        )
    if any(token in query for token in ["cá nhân", "nhớ", "tôi thường", "phù hợp"]):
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
    if any(
        token in query
        for token in [
            "tóm tắt",
            "tình trạng",
            "bệnh gan",
            "hình ảnh",
            "siêu âm",
            "fibroscan",
        ]
    ):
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
    return RoutePlan(
        "general_rag",
        patient_ref_code,
        "unspecified",
        entities,
        False,
        True,
        True,
        ["encounter_overview", "clinical_note"],
        "clinical_summary_prompt",
    )
