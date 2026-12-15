from __future__ import annotations

import hashlib
from dataclasses import replace

from config.models import ClinicalChunk, NormalizedClinicalBundle


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _chunk(
    chunk_type: str,
    patient_ref: str,
    exam_ref: str | None,
    source_type: str,
    source_ref: str,
    parent_ref: str | None,
    date: str | None,
    text: str,
) -> ClinicalChunk:
    digest = _sha(text)
    return ClinicalChunk(
        chunk_ref_code=f"CHK:{patient_ref}:{chunk_type}:{source_ref}:{digest[:12]}",
        tenant_id="default",
        patient_ref_code=patient_ref,
        examination_ref_code=exam_ref,
        chunk_type=chunk_type,
        source_ref_type=source_type,
        source_ref_code=source_ref,
        parent_ref_code=parent_ref,
        date=date,
        text=text,
        content_sha256=digest,
    )


def build_chunks(
    bundle: NormalizedClinicalBundle,
    *,
    tenant_id: str = "default",
) -> list[ClinicalChunk]:
    """Build searchable chunks, stamping every chunk with ``tenant_id``."""
    chunks: list[ClinicalChunk] = []
    items_by_panel: dict[str, list] = {}
    for item in bundle.lab_items:
        items_by_panel.setdefault(item.test_ref_code, []).append(item)

    for exam in bundle.examinations:
        raw = exam.raw_payload
        narrative = " | ".join(
            str(raw.get(field) or "").strip()
            for field in [
                "pathological",
                "medical_history",
                "diagnose",
                "summary",
                "note",
            ]
            if raw.get(field)
        )
        vitals = f"BP={exam.blood_pressure_raw}; BMI={exam.bmi}; weight={exam.weight}; height={exam.height}"
        overview = f"Encounter {exam.examination_ref_code} for patient {exam.patient_ref_code} on {exam.date_of_examination}. {narrative}. {vitals}"
        chunks.append(
            _chunk(
                "encounter_overview",
                exam.patient_ref_code,
                exam.examination_ref_code,
                "examination",
                exam.examination_ref_code,
                None,
                exam.date_of_examination,
                overview,
            )
        )
        # Per-field chunks to match the prompt's vector_filter.chunk_type
        # vocabulary (exam_diagnosis, exam_summary, exam_medical_history,
        # exam_pathological, exam_note, exam_note_other).
        field_to_chunk_type = [
            ("diagnose", "exam_diagnosis"),
            ("summary", "exam_summary"),
            ("medical_history", "exam_medical_history"),
            ("pathological", "exam_pathological"),
            ("note", "exam_note"),
        ]
        for field, chunk_type in field_to_chunk_type:
            value = (raw.get(field) or "").strip()
            if not value:
                continue
            chunks.append(
                _chunk(
                    chunk_type,
                    exam.patient_ref_code,
                    exam.examination_ref_code,
                    "examination",
                    exam.examination_ref_code,
                    None,
                    exam.date_of_examination,
                    value,
                )
            )
        if narrative:
            chunks.append(
                _chunk(
                    "clinical_note",
                    exam.patient_ref_code,
                    exam.examination_ref_code,
                    "examination",
                    exam.examination_ref_code,
                    None,
                exam.date_of_examination,
                narrative,
                )
            )

    for panel in bundle.lab_panels:
        items = items_by_panel.get(panel.test_ref_code, [])
        item_lines = [
            f"{item.action_name or item.action_code}: {item.result} {item.unit or ''} (normal {item.normal_value or 'unknown'})"
            for item in items
        ]
        text = (
            f"Lab panel {panel.test_ref_code} {panel.action_name or panel.action_code}: "
            + "; ".join(item_lines)
        )
        chunks.append(
            _chunk(
                "lab_panel",
                bundle.patient_ref_code,
                panel.examination_ref_code,
                "test",
                panel.test_ref_code,
                panel.examination_ref_code,
                items[0].date_of_examination if items else None,
                text,
            )
        )
        # Embed ALL lab items (not just abnormal) for accuracy-first retrieval
        for item in items:
            item_text = (
                f"Lab result {item.canonical_name}: {item.result} {item.unit or ''}; "
                f"normal range {item.normal_value or 'unknown'}"
            )
            chunks.append(
                _chunk(
                    "lab_item",
                    bundle.patient_ref_code,
                    item.examination_ref_code,
                    "test_item",
                    item.test_item_ref_code,
                    item.test_ref_code,
                    item.date_of_examination,
                    item_text,
                )
            )

    for report in bundle.image_reports:
        text = f"Imaging {report.image_analyse_ref_code} {report.request or ''}: {report.summary or ''}"
        chunks.append(
            _chunk(
                "image_report",
                bundle.patient_ref_code,
                report.examination_ref_code,
                "image_analyse",
                report.image_analyse_ref_code,
                report.examination_ref_code,
                report.date_of_examination,
                text,
            )
        )

    drug_items_by_rx: dict[str, list] = {}
    for item in bundle.drug_items:
        drug_items_by_rx.setdefault(item.drug_ref_code, []).append(item)
    for rx in bundle.prescriptions:
        items = drug_items_by_rx.get(rx.drug_ref_code, [])
        text = f"Prescription {rx.drug_ref_code}: {rx.notes or ''}; " + "; ".join(
            f"{item.supplies_name}: {item.quantity} {item.unit_name or ''} {item.uses or ''}"
            for item in items
        )
        chunks.append(
            _chunk(
                "prescription",
                bundle.patient_ref_code,
                rx.examination_ref_code,
                "drug",
                rx.drug_ref_code,
                rx.examination_ref_code,
                None,
                text,
            )
        )
        for item in items:
            item_text = f"Drug order {item.drug_item_ref_code}: {item.supplies_name}; quantity {item.quantity} {item.unit_name or ''}; uses {item.uses or ''}"
            chunks.append(
                _chunk(
                    "drug_item",
                    bundle.patient_ref_code,
                    item.examination_ref_code,
                    "drug_item",
                    item.drug_item_ref_code,
                    item.drug_ref_code,
                    None,
                    item_text,
                )
            )
            if item.uses and item.uses.strip():
                chunks.append(
                    _chunk(
                        "drug_uses",
                        bundle.patient_ref_code,
                        item.examination_ref_code,
                        "drug_item",
                        item.drug_item_ref_code,
                        item.drug_ref_code,
                        None,
                        f"Usage instruction for {item.supplies_name}: {item.uses.strip()}",
                    )
                )

    return [replace(chunk, tenant_id=tenant_id) for chunk in chunks]
