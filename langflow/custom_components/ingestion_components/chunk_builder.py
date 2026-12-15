"""Clinical chunk builder: turn NormalizedClinicalBundle into searchable chunks.

Thin Langflow wrapper around `ingestion.chunks.build_chunks`.
Receives a pre-normalized bundle dict from NormalizedBundle component.
"""
from __future__ import annotations

import logging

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
from ingestion.chunks import build_chunks
from lfx.custom import Component
from lfx.io import DataInput, Output
from lfx.schema import Data

logger = logging.getLogger(__name__)


def _from_dict(data: dict) -> NormalizedClinicalBundle:
    """Reconstruct a NormalizedClinicalBundle from the dict produced by asdict()."""
    return NormalizedClinicalBundle(
        patient_ref_code=data["patient_ref_code"],
        examinations=[NormalizedExam(**e) for e in data.get("examinations", [])],
        image_reports=[ImageReport(**r) for r in data.get("image_reports", [])],
        lab_panels=[LabPanel(**p) for p in data.get("lab_panels", [])],
        lab_items=[LabItem(**i) for i in data.get("lab_items", [])],
        prescriptions=[Prescription(**p) for p in data.get("prescriptions", [])],
        drug_items=[DrugItem(**d) for d in data.get("drug_items", [])],
    )


class ChunkBuilder(Component):
    display_name = "Chunk Builder"
    description = "Build searchable chunks from a pre-normalized clinical bundle."
    icon = "layers"
    group_outputs = True

    inputs = [
        DataInput(
            name="bundle_data",
            display_name="Bundle Data",
            input_types=["JSON"],
            info="Normalized clinical bundle from NormalizedBundle component.",
        ),
    ]

    outputs = [
        Output(
            display_name="Chunks",
            name="chunks",
            method="build_chunks",
        )
    ]

    def build_chunks(self) -> list[Data]:
        """Return chunks as a list of Data, one per chunk.

        Receives a pre-normalized bundle dict (from NormalizedBundle via asdict),
        reconstructs the typed dataclass, then delegates to ingestion.chunks.build_chunks.

        Each Data uses 'text' as the text_key so QdrantVectorStoreComponent's
        `to_lc_document()` maps it to Langchain Document.page_content and
        the remaining fields become metadata (all string-coerced, JSON-safe).
        """
        try:
            bundle_dict = self.bundle_data.data["bundle"]
        except (AttributeError, KeyError, TypeError):
            logger.exception("bundle_data missing or malformed — expected Data with bundle key")
            return []

        if not isinstance(bundle_dict, dict):
            logger.warning("bundle_data['bundle'] is not a dict, got %s", type(bundle_dict).__name__)
            return []

        try:
            bundle = _from_dict(bundle_dict)
        except Exception:
            logger.exception("Failed to reconstruct NormalizedClinicalBundle from dict")
            return []

        try:
            chunks = build_chunks(bundle, tenant_id=get_settings().tenant_id)
        except Exception:
            logger.exception("build_chunks failed")
            return []

        return [
            Data(
                data={
                    "text": chunk.text,
                    "chunk_ref_code": chunk.chunk_ref_code,
                    "tenant_id": chunk.tenant_id,
                    "patient_ref_code": chunk.patient_ref_code,
                    "examination_ref_code": chunk.examination_ref_code or "",
                    "chunk_type": chunk.chunk_type,
                    "source_ref_type": chunk.source_ref_type,
                    "source_ref_code": chunk.source_ref_code,
                    "parent_ref_code": chunk.parent_ref_code or "",
                    "date": chunk.date or "",
                    "content_sha256": chunk.content_sha256,
                }
            )
            for chunk in chunks
        ]