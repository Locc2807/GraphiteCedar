"""Qdrant payload builder for clinical chunks."""
from __future__ import annotations

import uuid

from .models import ClinicalChunk

QDRANT_POINT_NAMESPACE = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")


def make_qdrant_point_id(tenant_id: str, chunk_ref_code: str) -> str:
    """Deterministic UUID5 point ID for a clinical chunk."""
    return str(uuid.uuid5(QDRANT_POINT_NAMESPACE, f"{tenant_id}:{chunk_ref_code}"))


def build_qdrant_payload(chunk: ClinicalChunk) -> dict[str, object]:
    """Build Qdrant payload including text for retrieval without PG round-trip."""
    return {
        "tenant_id": chunk.tenant_id,
        "patient_ref_code": chunk.patient_ref_code,
        "examination_ref_code": chunk.examination_ref_code,
        "chunk_ref_code": chunk.chunk_ref_code,
        "chunk_type": chunk.chunk_type,
        "source_ref_type": chunk.source_ref_type,
        "source_ref_code": chunk.source_ref_code,
        "parent_ref_code": chunk.parent_ref_code,
        "date": chunk.date,
        "is_abnormal": chunk.is_abnormal,
        "text": chunk.text_for_embedding,
    }
