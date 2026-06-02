from __future__ import annotations

import uuid

from .models import ClinicalChunk


# Fixed namespace for deterministic UUID5 point IDs.
# Using uuid.NAMESPACE_DNS as a stable base.
QDRANT_POINT_NAMESPACE = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")


def make_qdrant_point_id(tenant_id: str, chunk_ref_code: str) -> str:
    """Generate a deterministic UUID5 point ID for a clinical chunk.

    Combines tenant_id and chunk_ref_code so the same chunk always maps
    to the same Qdrant point ID across runs.
    """
    return str(uuid.uuid5(QDRANT_POINT_NAMESPACE, f"{tenant_id}:{chunk_ref_code}"))


ALLOWED_QDRANT_PAYLOAD_FIELDS = {
    "tenant_id",
    "patient_ref_code",
    "chunk_ref_code",
    "chunk_type",
    "date",
    "source_ref_type",
    "source_ref_code",
    "parent_ref_code",
    "examination_ref_code",
    "is_abnormal",
}


def build_qdrant_payload(chunk: ClinicalChunk) -> dict[str, object]:
    return {
        "tenant_id": chunk.tenant_id,
        "patient_ref_code": chunk.patient_ref_code,
        "chunk_ref_code": chunk.chunk_ref_code,
        "chunk_type": chunk.chunk_type,
        "date": chunk.date,
        "source_ref_type": chunk.source_ref_type,
        "source_ref_code": chunk.source_ref_code,
        "parent_ref_code": chunk.parent_ref_code,
        "examination_ref_code": chunk.examination_ref_code,
        "is_abnormal": chunk.is_abnormal,
    }
