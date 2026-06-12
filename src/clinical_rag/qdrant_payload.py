from __future__ import annotations

from .models import ClinicalChunk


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
