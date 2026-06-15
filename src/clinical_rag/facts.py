from __future__ import annotations

import hashlib

from .models import FactCandidate


ALLOWED_FACT_TYPES = {
    "adherence",
    "communication",
    "lifestyle",
    "preference",
    "goal",
    "constraint",
    "symptom_context",
    "care_plan_preference",
}


def _ref(content: str) -> str:
    return "MSG_" + hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]


def extract_fact_candidates(
    patient_ref_code: str, chat_messages: list[dict[str, str]]
) -> list[FactCandidate]:
    facts: list[FactCandidate] = []
    for message in chat_messages:
        if message.get("role") != "user":
            continue
        content = message.get("content", "")
        lowered = content.lower()
        source_ref = _ref(content)
        if "quên" in lowered and "thuốc" in lowered:
            facts.append(
                FactCandidate(
                    patient_ref_code,
                    "adherence",
                    content,
                    "often_forgets_medication",
                    0.86,
                    "chat_message",
                    source_ref,
                    "medical",
                )
            )
        if "checklist" in lowered or "ngắn" in lowered:
            facts.append(
                FactCandidate(
                    patient_ref_code,
                    "communication",
                    content,
                    "prefers_short_checklist",
                    0.84,
                    "chat_message",
                    source_ref,
                )
            )
        if "tránh rượu" in lowered or "kiêng bia" in lowered or "kiêng rượu" in lowered:
            facts.append(
                FactCandidate(
                    patient_ref_code,
                    "lifestyle",
                    content,
                    "avoids_alcohol",
                    0.82,
                    "chat_message",
                    source_ref,
                    "medical",
                )
            )
    return facts


def fact_candidates_from_llm_json(
    patient_ref_code: str, payload: dict, source_ref_code: str
) -> list[FactCandidate]:
    facts: list[FactCandidate] = []
    raw_facts = payload.get("facts", [])
    if not isinstance(raw_facts, list):
        return facts
    for item in raw_facts:
        if not isinstance(item, dict):
            continue
        fact_type = item.get("fact_type")
        if fact_type not in ALLOWED_FACT_TYPES:
            continue
        content = str(item.get("content") or "").strip()
        normalized = str(item.get("normalized_content") or "").strip()
        if not content or not normalized:
            continue
        facts.append(
            FactCandidate(
                patient_ref_code=patient_ref_code,
                fact_type=fact_type,
                content=content,
                normalized_content=normalized,
                confidence=float(item.get("confidence", 0.5)),
                source_type="chat_message",
                source_ref_code=source_ref_code,
                sensitivity=item.get("sensitivity", "normal"),
                ttl_days=item.get("ttl_days"),
            )
        )
    return facts
