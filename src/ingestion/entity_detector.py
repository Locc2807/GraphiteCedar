"""Detect medical entities from a normalized clinical bundle.

Produces EntityMention records for the knowledge_registry / entity_mentions
tables. Detection is rule-based:
  - diagnose field        -> disease entities
  - drug_items            -> drug entities
  - lab_items             -> lab_marker entities
  - summary/pathological  -> symptom entities (basic keyword matching)
"""
from __future__ import annotations

import hashlib
from typing import Any

from config.models import EntityMention, NormalizedClinicalBundle

# Basic Vietnamese symptom keywords for keyword-based detection.
_SYMPTOM_KEYWORDS: tuple[str, ...] = (
    "sốt",
    "đau đầu",
    "đau bụng",
    "đau ngực",
    "mệt mỏi",
    "buồn nôn",
    "nôn",
    "tiêu chảy",
    "ho",
    "khó thở",
    "chán ăn",
    "sụt cân",
    "vàng da",
    "phù",
    "ngứa",
    "chóng mặt",
    "hụt hơi",
    "đau khớp",
    "đau lưng",
    "mất ngủ",
)


def _entity_key(canonical_name: str) -> str:
    """Deterministic entity key as SHA-256 hash of the canonical name."""
    return hashlib.sha256(canonical_name.encode("utf-8")).hexdigest()


def _clean(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(value.split()).strip()


def detect_entities(bundle: NormalizedClinicalBundle) -> list[EntityMention]:
    """Detect medical entities from a normalized clinical bundle.

    Returns a deduplicated list of EntityMention records keyed by
    (entity_key, patient_ref_code, examination_ref_code).
    """
    seen: set[tuple[str, str, str | None]] = set()
    mentions: list[EntityMention] = []

    def _add(
        entity_type: str,
        raw_name: str,
        canonical_name: str,
        examination_ref_code: str | None,
        patient_ref_code: str,
        mention_context: str,
        mention_type: str,
    ) -> None:
        canonical = _clean(canonical_name)
        if not canonical:
            return
        key = _entity_key(canonical.lower())
        dedup_key = (key, patient_ref_code, examination_ref_code)
        if dedup_key in seen:
            return
        seen.add(dedup_key)
        mentions.append(
            EntityMention(
                entity_type=entity_type,
                raw_name=_clean(raw_name),
                canonical_name=canonical,
                entity_key=key,
                examination_ref_code=examination_ref_code,
                patient_ref_code=patient_ref_code,
                mention_context=mention_context,
                mention_type=mention_type,
            )
        )

    # Diseases from diagnose field
    for exam in bundle.examinations:
        diagnose = _clean(exam.raw_payload.get("diagnose"))
        if diagnose:
            _add(
                "disease",
                diagnose,
                diagnose,
                exam.examination_ref_code,
                exam.patient_ref_code,
                f"diagnose: {diagnose}",
                "diagnosis",
            )

    # Drugs from drug_items
    for item in bundle.drug_items:
        name = item.canonical_drug_name or item.supplies_name or item.supplies_code
        if name:
            _add(
                "drug",
                name,
                name,
                item.examination_ref_code,
                bundle.patient_ref_code,
                f"prescribed: {name}",
                "medication",
            )

    # Lab markers from lab_items
    for item in bundle.lab_items:
        name = item.canonical_name
        if name:
            _add(
                "lab_marker",
                name,
                name,
                item.examination_ref_code,
                bundle.patient_ref_code,
                f"lab result: {name} = {item.result_raw or ''}",
                "lab_result",
            )

    # Symptoms from summary/pathological via basic keyword matching
    for exam in bundle.examinations:
        raw = exam.raw_payload
        text = f"{_clean(raw.get('summary'))} {_clean(raw.get('pathological'))}".lower()
        if not text.strip():
            continue
        for keyword in _SYMPTOM_KEYWORDS:
            if keyword in text:
                _add(
                    "symptom",
                    keyword,
                    keyword,
                    exam.examination_ref_code,
                    exam.patient_ref_code,
                    f"mentioned in clinical note: {keyword}",
                    "symptom",
                )

    return mentions
