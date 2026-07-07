"""Entity detector: detect medical entities from a normalized bundle and
persist them to PostgreSQL via the knowledge registry.

Thin Langflow wrapper around `ingestion.entity_detector.detect_entities`
and `ingestion.postgres_repo.PostgresRepository.upsert_entity_mentions`.
Receives a pre-normalized bundle dict from NormalizedBundle component.
"""
from __future__ import annotations

import logging
from typing import Any

from config.config import get_settings
from config.models import (
    DrugItem,
    ImageReport,
    LabItem,
    LabPanel,
    NormalizedClinicalBundle,
    NormalizedExam,
    Prescription,
)
from ingestion.entity_detector import detect_entities
from ingestion.postgres_repo import PostgresRepository
from lfx.custom import Component
from lfx.io import DataInput, Output
from lfx.schema import Data

logger = logging.getLogger(__name__)


class EntityDetector(Component):
    display_name = "Entity Detector"
    description = (
        "Detect medical entities (diseases, drugs, lab markers, symptoms) "
        "from a normalized bundle dict and persist them to the knowledge "
        "registry in PostgreSQL. Receives pre-normalized data from "
        "NormalizedBundle component."
    )
    icon = "search"

    inputs = [
        DataInput(
            name="bundle_data",
            display_name="Bundle Data",
            input_types=["Message"],
            info="Normalized bundle dict from NormalizedBundle component.",
        ),
    ]

    outputs = [
        Output(
            display_name="Entity Result",
            name="entity_result",
            method="detect_entities",
        ),
    ]

    @staticmethod
    def _from_dict(data: dict[str, Any]) -> NormalizedClinicalBundle:
        """Reconstruct NormalizedClinicalBundle from an asdict()-produced dict."""

        def _exam(d: dict) -> NormalizedExam:
            return NormalizedExam(**d)

        def _image(d: dict) -> ImageReport:
            return ImageReport(**d)

        def _panel(d: dict) -> LabPanel:
            return LabPanel(**d)

        def _item(d: dict) -> LabItem:
            return LabItem(**d)

        def _rx(d: dict) -> Prescription:
            return Prescription(**d)

        def _drug(d: dict) -> DrugItem:
            return DrugItem(**d)

        return NormalizedClinicalBundle(
            patient_ref_code=data["patient_ref_code"],
            examinations=[_exam(e) for e in data.get("examinations", [])],
            image_reports=[_image(r) for r in data.get("image_reports", [])],
            lab_panels=[_panel(p) for p in data.get("lab_panels", [])],
            lab_items=[_item(i) for i in data.get("lab_items", [])],
            prescriptions=[_rx(p) for p in data.get("prescriptions", [])],
            drug_items=[_drug(d) for d in data.get("drug_items", [])],
        )

    def detect_entities(self) -> Data:
        raw = self.bundle_data
        if isinstance(raw, Data):
            bundle_dict: dict[str, Any] | None = raw.data.get("bundle")
        else:
            bundle_dict = None

        if not bundle_dict:
            logger.warning("Entity detector received an empty bundle.")
            return Data(data={"entities_detected": 0, "patient_ref_code": "", "error": "empty bundle"})

        try:
            bundle = self._from_dict(bundle_dict)
        except Exception as exc:
            logger.exception("Failed to reconstruct NormalizedClinicalBundle from dict")
            return Data(data={"entities_detected": 0, "patient_ref_code": "", "error": str(exc)})

        try:
            mentions = detect_entities(bundle)
        except Exception as exc:
            logger.exception("detect_entities failed")
            return Data(data={"entities_detected": 0, "patient_ref_code": bundle.patient_ref_code, "error": str(exc)})

        settings = get_settings()

        try:
            repo = PostgresRepository(settings.postgres_dsn)
            repo.upsert_entity_mentions(mentions)
        except Exception as exc:
            logger.exception("PostgreSQL upsert_entity_mentions failed")
            return Data(
                data={
                    "entities_detected": len(mentions),
                    "patient_ref_code": bundle.patient_ref_code,
                    "error": str(exc),
                }
            )

        return Data(
            data={
                "entities_detected": len(mentions),
                "patient_ref_code": bundle.patient_ref_code,
            }
        )
