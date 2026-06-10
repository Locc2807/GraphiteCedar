from __future__ import annotations

import hashlib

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
    is_abnormal: bool,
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
        is_abnormal=is_abnormal,
        text_for_embedding=text,
        content_sha256=digest,
    )


def build_chunks(bundle: NormalizedClinicalBundle) -> list[ClinicalChunk]:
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
        vitals = f"BP={exam.blood_pressure_raw}; BMI={exam.bmi_raw}; weight={exam.weight_raw}; height={exam.height_raw}"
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
                False,
                overview,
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
                    False,
                    narrative,
                )
            )

    for panel in bundle.lab_panels:
        items = items_by_panel.get(panel.test_ref_code, [])
        item_lines = [
            f"{item.action_name or item.action_code}: {item.result_raw} {item.unit or ''} (normal {item.normal_value_raw or 'unknown'})"
            for item in items
        ]
        text = (
            f"Lab panel {panel.test_ref_code} {panel.action_name or panel.action_code}: "
            + "; ".join(item_lines)
        )
        chunks.append(
            _chunk(
                "lab_panel",
                panel.patient_ref_code,
                panel.examination_ref_code,
                "test",
                panel.test_ref_code,
                panel.examination_ref_code,
                items[0].date_of_examination if items else None,
                any(item.abnormal_flag is True for item in items),
                text,
            )
        )
        # Embed ALL lab items (not just abnormal) for accuracy-first retrieval
        for item in items:
            abnormal_tag = " [ABNORMAL]" if item.abnormal_flag is True else ""
            item_text = (
                f"Lab result {item.canonical_name}: {item.result_raw} {item.unit or ''}; "
                f"normal range {item.normal_value_raw or 'unknown'}{abnormal_tag}"
            )
            if item.abnormal_reason:
                item_text += f"; {item.abnormal_reason}"
            chunks.append(
                _chunk(
                    "lab_item",
                    item.patient_ref_code,
                    item.examination_ref_code,
                    "test_item",
                    item.test_item_ref_code,
                    item.test_ref_code,
                    item.date_of_examination,
                    item.abnormal_flag is True,
                    item_text,
                )
            )

    for report in bundle.image_reports:
        text = f"Imaging {report.image_analyse_ref_code} {report.request or ''}: {report.summary or ''}"
        chunks.append(
            _chunk(
                "imaging_report",
                report.patient_ref_code,
                report.examination_ref_code,
                "image_analyse",
                report.image_analyse_ref_code,
                report.examination_ref_code,
                report.date_of_examination,
                False,
                text,
            )
        )

    drug_items_by_rx: dict[str, list] = {}
    for item in bundle.drug_items:
        drug_items_by_rx.setdefault(item.drug_ref_code, []).append(item)
    for rx in bundle.prescriptions:
        items = drug_items_by_rx.get(rx.drug_ref_code, [])
        text = f"Prescription {rx.drug_ref_code}: {rx.notes or ''}; " + "; ".join(
            f"{item.supplies_name}: {item.quantity_raw} {item.unit_name or ''} {item.uses or ''}"
            for item in items
        )
        chunks.append(
            _chunk(
                "prescription",
                rx.patient_ref_code,
                rx.examination_ref_code,
                "drug",
                rx.drug_ref_code,
                rx.examination_ref_code,
                None,
                False,
                text,
            )
        )
        for item in items:
            item_text = f"Drug order {item.drug_item_ref_code}: {item.supplies_name}; quantity {item.quantity_raw} {item.unit_name or ''}; uses {item.uses or ''}"
            chunks.append(
                _chunk(
                    "drug_item",
                    item.patient_ref_code,
                    item.examination_ref_code,
                    "drug_item",
                    item.drug_item_ref_code,
                    item.drug_ref_code,
                    None,
                    False,
                    item_text,
                )
            )

    return chunks
