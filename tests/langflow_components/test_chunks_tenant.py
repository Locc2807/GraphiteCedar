"""build_chunks must stamp the configured tenant_id on every chunk."""
from __future__ import annotations

from config.models import NormalizedClinicalBundle, NormalizedExam
from ingestion.chunks import build_chunks


def _bundle() -> NormalizedClinicalBundle:
    exam = NormalizedExam(
        patient_ref_code="P1",
        examination_ref_code="E1",
        date_of_examination="2024-01-15",
        blood_pressure_raw="120/80",
        systolic=120,
        diastolic=80,
        heart_rate=None,
        temperature=None,
        breathing_rate=None,
        weight=None,
        height=None,
        bmi=None,
        raw_payload={"diagnose": "Viêm gan B", "note": "Tái khám"},
    )
    return NormalizedClinicalBundle(patient_ref_code="P1", examinations=[exam])


def test_chunks_use_requested_tenant():
    chunks = build_chunks(_bundle(), tenant_id="hospital-a")

    assert chunks
    assert {c.tenant_id for c in chunks} == {"hospital-a"}


def test_chunks_default_tenant_is_unchanged():
    chunks = build_chunks(_bundle())

    assert {c.tenant_id for c in chunks} == {"default"}


def test_tenant_does_not_change_chunk_ids_or_content():
    a = build_chunks(_bundle(), tenant_id="a")
    b = build_chunks(_bundle(), tenant_id="b")

    assert [c.chunk_ref_code for c in a] == [c.chunk_ref_code for c in b]
    assert [c.content_sha256 for c in a] == [c.content_sha256 for c in b]
