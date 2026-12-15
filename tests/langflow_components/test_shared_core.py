"""Shared core used by both the in-process API and the Langflow components."""
from __future__ import annotations

from config.models import ClinicalChunk
from config.qdrant_payload import build_qdrant_payload, make_qdrant_point_id
from retrieval.context_fusion import fuse_context, render_context

FLAT_RECORD = {
    "text": "ALT 23 U/l",
    "chunk_ref_code": "CHK:P1:lab_item:L1:abc",
    "tenant_id": "hospital-a",
    "patient_ref_code": "P1",
    "examination_ref_code": "",
    "chunk_type": "lab_item",
    "source_ref_type": "lab_item",
    "source_ref_code": "L1",
    "parent_ref_code": "",
    "date": "",
    "content_sha256": "abc",
}


def test_from_record_turns_blank_optionals_into_none():
    chunk = ClinicalChunk.from_record(FLAT_RECORD)

    assert chunk.examination_ref_code is None
    assert chunk.parent_ref_code is None
    assert chunk.date is None
    assert chunk.tenant_id == "hospital-a"
    assert chunk.text == "ALT 23 U/l"


def test_from_record_keeps_real_values_and_defaults_tenant():
    chunk = ClinicalChunk.from_record(
        {**FLAT_RECORD, "tenant_id": "", "examination_ref_code": "E1", "date": "2024-01-15"}
    )

    assert chunk.tenant_id == "default"
    assert chunk.examination_ref_code == "E1"
    assert chunk.date == "2024-01-15"


def test_flat_and_native_paths_produce_the_same_payload_and_point_id():
    """The Langflow path (flat dict) and the API path (ClinicalChunk) must agree."""
    native = ClinicalChunk(
        chunk_ref_code=FLAT_RECORD["chunk_ref_code"],
        tenant_id="hospital-a",
        patient_ref_code="P1",
        examination_ref_code=None,
        chunk_type="lab_item",
        source_ref_type="lab_item",
        source_ref_code="L1",
        parent_ref_code=None,
        date=None,
        text="ALT 23 U/l",
        content_sha256="abc",
    )
    from_flow = ClinicalChunk.from_record(FLAT_RECORD)

    assert build_qdrant_payload(from_flow) == build_qdrant_payload(native)
    assert make_qdrant_point_id(from_flow.tenant_id, from_flow.chunk_ref_code) == (
        make_qdrant_point_id(native.tenant_id, native.chunk_ref_code)
    )


def test_render_context_empty():
    assert render_context(fuse_context([], [], [], [])) == "Không có dữ liệu ngữ cảnh."


def test_render_context_sections():
    fused = fuse_context(
        [{"text": "sql row", "source": "sql", "chunk_ref_code": "S1", "score": 0.4}],
        [{"text": "vector hit", "chunk_ref_code": "V1", "score": 0.9}],
        [],
        [{"memory_key": "allergy", "memory_value": "penicillin"}],
    )

    text = render_context(fused)

    assert text.index("=== Ngữ cảnh y khoa ===") < text.index("=== Dữ liệu cấu trúc ===")
    assert "vector hit" in text and "sql row" in text
    assert "=== Ghi chú đặc biệt ===" in text
    assert "allergy: penicillin" in text
