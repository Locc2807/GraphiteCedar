from __future__ import annotations

import hashlib

from .models import FactCandidate


def _ref(content: str) -> str:
    return "MSG_" + hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]


def extract_fact_candidates(patient_ref_code: str, chat_messages: list[dict[str, str]]) -> list[FactCandidate]:
    facts: list[FactCandidate] = []
    for message in chat_messages:
        if message.get("role") != "user":
            continue
        content = message.get("content", "")
        lowered = content.lower()
        source_ref = _ref(content)
        if "quên" in lowered and "thuốc" in lowered:
            facts.append(FactCandidate(patient_ref_code, "adherence", content, "often_forgets_medication", 0.86, "chat_message", source_ref, "medical"))
        if "checklist" in lowered or "ngắn" in lowered:
            facts.append(FactCandidate(patient_ref_code, "communication", content, "prefers_short_checklist", 0.84, "chat_message", source_ref))
        if "tránh rượu" in lowered or "kiêng bia" in lowered or "kiêng rượu" in lowered:
            facts.append(FactCandidate(patient_ref_code, "lifestyle", content, "avoids_alcohol", 0.82, "chat_message", source_ref, "medical"))
    return facts
