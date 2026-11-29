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
        text=text.strip(),
        content_sha256=digest,
    )


def build_chunks(bundle: NormalizedClinicalBundle) -> list[ClinicalChunk]:
    chunks: list[ClinicalChunk] = []
    items_by_panel: dict[str, list] = {}
    for item in bundle.lab_items:
        items_by_panel.setdefault(item.test_ref_code, []).append(item)

    for exam in bundle.examinations:
        raw = exam.raw_payload
        
        # Context header to prepend to every chunk
        date_str = f" on {exam.date_of_examination}" if exam.date_of_examination else ""
        ctx = f"Patient {exam.patient_ref_code}{date_str} (Exam {exam.examination_ref_code})"

        # 1. Narrative Fields
        narrative_parts = []
        for field, label in [
            ("medical_history", "Medical History"),
            ("pathological", "Pathology/Symptoms"),
            ("diagnose", "Diagnosis"),
            ("summary", "Clinical Summary"),
            ("note", "Notes"),
        ]:
            val = str(raw.get(field) or "").strip()
            if val:
                narrative_parts.append(f"{label}: {val}")
        
        narrative = " | ".join(narrative_parts)

        # 2. Vitals
        vitals_parts = []
        if exam.blood_pressure_raw: vitals_parts.append(f"BP {exam.blood_pressure_raw} mmHg")
        if exam.heart_rate: vitals_parts.append(f"HR {exam.heart_rate} bpm")
        if exam.temperature: vitals_parts.append(f"Temp {exam.temperature}°C")
        if exam.breathing_rate: vitals_parts.append(f"RR {exam.breathing_rate} /min")
        if exam.weight: vitals_parts.append(f"Weight {exam.weight} kg")
        if exam.height: vitals_parts.append(f"Height {exam.height} cm")
        if exam.bmi: vitals_parts.append(f"BMI {exam.bmi}")
        vitals = ", ".join(vitals_parts) if vitals_parts else "No vitals recorded"

        # 3. Encounter Overview
        overview = f"{ctx} - Encounter Overview. {narrative}. Vitals: {vitals}."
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

        # 4. Individual Field Chunks (for targeted retrieval)
        field_to_chunk_type = [
            ("diagnose", "exam_diagnosis", "Diagnosis"),
            ("summary", "exam_summary", "Clinical Summary"),
            ("medical_history", "exam_medical_history", "Medical History"),
            ("pathological", "exam_pathological", "Pathology/Symptoms"),
            ("note", "exam_note", "Clinical Note"),
        ]
        for field, chunk_type, label in field_to_chunk_type:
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
                    f"{ctx} - {label}: {value}",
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
                    f"{ctx} - Full Clinical Note. {narrative}",
                )
            )

    # 5. Lab Panels & Items
    for panel in bundle.lab_panels:
        # Resolve dates
        items = items_by_panel.get(panel.test_ref_code, [])
        panel_date = items[0].date_of_examination if items and items[0].date_of_examination else None
        date_str = f" on {panel_date}" if panel_date else ""
        ctx = f"Patient {bundle.patient_ref_code}{date_str}"
        
        panel_name = panel.action_name or panel.action_code or panel.test_code or "Unknown Test"

        item_lines = [
            f"{item.action_name or item.action_code or item.canonical_name}: {item.result} {item.unit or ''} (normal: {item.normal_value or 'unknown'})"
            for item in items
        ]
        
        panel_text = f"{ctx} - Lab Panel: {panel_name}. Results: " + "; ".join(item_lines)
        chunks.append(
            _chunk(
                "lab_panel",
                bundle.patient_ref_code,
                panel.examination_ref_code,
                "test",
                panel.test_ref_code,
                panel.examination_ref_code,
                panel_date,
                panel_text,
            )
        )
        
        # Individual lab items
        for item in items:
            item_date_str = f" on {item.date_of_examination}" if item.date_of_examination else ""
            item_ctx = f"Patient {bundle.patient_ref_code}{item_date_str}"
            item_name = item.canonical_name or item.action_name or item.action_code
            
            item_text = (
                f"{item_ctx} - Lab Result ({panel_name}). "
                f"{item_name}: {item.result} {item.unit or ''}; "
                f"normal range: {item.normal_value or 'unknown'}"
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

    # 6. Image Reports
    for report in bundle.image_reports:
        date_str = f" on {report.date_of_examination}" if report.date_of_examination else ""
        ctx = f"Patient {bundle.patient_ref_code}{date_str}"
        
        name = report.action_name or report.action_code or "Imaging"
        req = f" (Request: {report.request})" if report.request else ""
        
        text = f"{ctx} - {name} Report{req}. Findings/Summary: {report.summary or 'No summary provided'}"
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

    # 7. Prescriptions & Drugs
    drug_items_by_rx: dict[str, list] = {}
    for item in bundle.drug_items:
        drug_items_by_rx.setdefault(item.drug_ref_code, []).append(item)
        
    for rx in bundle.prescriptions:
        # Find the exam date to provide context (prescription doesn't have its own date)
        exam_date = None
        for exam in bundle.examinations:
            if exam.examination_ref_code == rx.examination_ref_code:
                exam_date = exam.date_of_examination
                break
                
        date_str = f" on {exam_date}" if exam_date else ""
        ctx = f"Patient {bundle.patient_ref_code}{date_str}"
        
        items = drug_items_by_rx.get(rx.drug_ref_code, [])
        item_lines = [
            f"{item.supplies_name} ({item.quantity} {item.unit_name or ''}) - usage: {item.uses or 'none'}"
            for item in items
        ]
        
        notes = f" Notes: {rx.notes}" if rx.notes else ""
        text = f"{ctx} - Prescription Order.{notes} Medications: " + "; ".join(item_lines)
        
        chunks.append(
            _chunk(
                "prescription",
                bundle.patient_ref_code,
                rx.examination_ref_code,
                "drug",
                rx.drug_ref_code,
                rx.examination_ref_code,
                exam_date,
                text,
            )
        )
        
        for item in items:
            item_text = (
                f"{ctx} - Medication Order. "
                f"Drug: {item.supplies_name}; Quantity: {item.quantity} {item.unit_name or ''}; "
                f"Instructions: {item.uses or 'None provided'}"
            )
            chunks.append(
                _chunk(
                    "drug_item",
                    bundle.patient_ref_code,
                    item.examination_ref_code,
                    "drug_item",
                    item.drug_item_ref_code,
                    item.drug_ref_code,
                    exam_date,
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
                        exam_date,
                        f"{ctx} - Medication Usage Instruction. Drug: {item.supplies_name}. Instructions: {item.uses.strip()}",
                    )
                )

    return chunks
