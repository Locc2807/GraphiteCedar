from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any

from .models import ClinicalChunk, FactCandidate, NormalizedClinicalBundle
from .qdrant_payload import make_qdrant_point_id


def _sha_json(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


class PostgresRepository:
    def __init__(self, dsn: str):
        import psycopg

        self.dsn = dsn
        self.psycopg = psycopg

    def _connect(self):
        return self.psycopg.connect(self.dsn)

    def health(self) -> bool:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT 1")
            return cur.fetchone()[0] == 1

    def save_raw_file(
        self,
        *,
        file_ref_code: str,
        filename: str,
        tenant_id: str,
        patient_ref_code: str | None,
        content_sha256: str,
        raw_json: Any,
    ) -> None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO raw_clinical_files (file_ref_code, filename, original_filename, tenant_id, patient_ref_code, content_sha256, raw_json, ingestion_status)
                VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, 'uploaded')
                ON CONFLICT (file_ref_code) DO UPDATE SET patient_ref_code = EXCLUDED.patient_ref_code, ingestion_status = 'uploaded'
                """,
                (
                    file_ref_code,
                    filename,
                    filename,
                    tenant_id,
                    patient_ref_code,
                    content_sha256,
                    json.dumps(raw_json, ensure_ascii=False),
                ),
            )

    def create_ingestion_run(
        self,
        ingestion_run_ref_code: str,
        file_ref_code: str,
        status: str = "processing",
    ) -> None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO ingestion_runs (ingestion_run_ref_code, file_ref_code, status, started_at)
                VALUES (%s, %s, %s, now())
                ON CONFLICT (ingestion_run_ref_code) DO UPDATE SET status = EXCLUDED.status, started_at = now(), finished_at = NULL, error_message = NULL
                """,
                (ingestion_run_ref_code, file_ref_code, status),
            )

    def update_ingestion_run(
        self,
        ingestion_run_ref_code: str,
        *,
        status: str,
        error_message: str | None = None,
        counters: dict[str, Any] | None = None,
    ) -> None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "UPDATE ingestion_runs SET status = %s, error_message = %s, counters = %s::jsonb, finished_at = now() WHERE ingestion_run_ref_code = %s",
                (
                    status,
                    error_message,
                    json.dumps(counters or {}),
                    ingestion_run_ref_code,
                ),
            )

    def get_ingestion_run(self, ingestion_run_ref_code: str) -> dict[str, Any] | None:
        with (
            self._connect() as conn,
            conn.cursor(row_factory=self.psycopg.rows.dict_row) as cur,
        ):
            cur.execute(
                "SELECT * FROM ingestion_runs WHERE ingestion_run_ref_code = %s",
                (ingestion_run_ref_code,),
            )
            return cur.fetchone()

    def upsert_normalized_bundle(
        self, bundle: NormalizedClinicalBundle, file_ref_code: str
    ) -> None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "INSERT INTO patients (patient_ref_code, tenant_id, last_seen_at) VALUES (%s, 'default', now()) ON CONFLICT (patient_ref_code) DO UPDATE SET last_seen_at = now()",
                (bundle.patient_ref_code,),
            )
            for exam in bundle.examinations:
                raw = exam.raw_payload
                cur.execute(
                    """
                    INSERT INTO examinations (examination_ref_code, patient_ref_code, file_ref_code, date_of_examination, address, cause_of_examination, pathological_raw, pathological, medical_history_raw, medical_history, diagnose_raw, diagnose, summary_raw, summary, note_raw, note, blood_pressure_raw, systolic, diastolic, heart_rate_raw, heart_rate_num, temperature_raw, temperature_num, breathing_rate_raw, breathing_rate_num, weight_raw, weight_num, height_raw, height_num, bmi_raw, bmi_num, examined_by, examined_by_name, site_code, raw_payload, content_sha256)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s)
                    ON CONFLICT (examination_ref_code) DO UPDATE SET raw_payload = EXCLUDED.raw_payload, updated_at = now()
                    """,
                    (
                        exam.examination_ref_code,
                        exam.patient_ref_code,
                        file_ref_code,
                        exam.date_of_examination,
                        raw.get("address"),
                        raw.get("cause_of_examination"),
                        raw.get("pathological"),
                        raw.get("pathological"),
                        raw.get("medical_history"),
                        raw.get("medical_history"),
                        raw.get("diagnose"),
                        raw.get("diagnose"),
                        raw.get("summary"),
                        raw.get("summary"),
                        raw.get("note"),
                        raw.get("note"),
                        exam.blood_pressure_raw,
                        exam.systolic,
                        exam.diastolic,
                        exam.heart_rate_raw,
                        exam.heart_rate_num,
                        exam.temperature_raw,
                        exam.temperature_num,
                        exam.breathing_rate_raw,
                        exam.breathing_rate_num,
                        exam.weight_raw,
                        exam.weight_num,
                        exam.height_raw,
                        exam.height_num,
                        exam.bmi_raw,
                        exam.bmi_num,
                        raw.get("examined_by"),
                        raw.get("examined_by_name"),
                        raw.get("site_code"),
                        json.dumps(raw, ensure_ascii=False),
                        _sha_json(raw),
                    ),
                )
            for report in bundle.image_reports:
                cur.execute(
                    """
                    INSERT INTO image_reports (image_analyse_ref_code, examination_ref_code, patient_ref_code, date_of_examination, action_code, action_name, request, summary, image_links, raw_payload, content_sha256)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s::jsonb,%s)
                    ON CONFLICT (image_analyse_ref_code) DO UPDATE SET raw_payload = EXCLUDED.raw_payload
                    """,
                    (
                        report.image_analyse_ref_code,
                        report.examination_ref_code,
                        report.patient_ref_code,
                        report.date_of_examination,
                        report.action_code,
                        report.action_name,
                        report.request,
                        report.summary,
                        json.dumps(report.raw_payload.get("image_links") or []),
                        json.dumps(report.raw_payload, ensure_ascii=False),
                        _sha_json(report.raw_payload),
                    ),
                )
            for panel in bundle.lab_panels:
                cur.execute(
                    "INSERT INTO lab_panels (test_ref_code, examination_ref_code, patient_ref_code, test_code, examination_code, action_code, action_name, raw_payload, content_sha256) VALUES (%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s) ON CONFLICT (test_ref_code) DO UPDATE SET raw_payload = EXCLUDED.raw_payload",
                    (
                        panel.test_ref_code,
                        panel.examination_ref_code,
                        panel.patient_ref_code,
                        panel.raw_payload.get("test_code"),
                        panel.raw_payload.get("examination_code"),
                        panel.action_code,
                        panel.action_name,
                        json.dumps(panel.raw_payload, ensure_ascii=False),
                        _sha_json(panel.raw_payload),
                    ),
                )
            for item in bundle.lab_items:
                cur.execute(
                    "INSERT INTO lab_items (test_item_ref_code, test_ref_code, examination_ref_code, patient_ref_code, date_of_examination, action_code, action_name, canonical_name, result_raw, results_raw, value_num, result_num, result_text, unit, normal_value_raw, abnormal_flag, abnormal_direction, abnormal_reason, raw_payload, content_sha256) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s) ON CONFLICT (test_item_ref_code) DO UPDATE SET raw_payload = EXCLUDED.raw_payload",
                    (
                        item.test_item_ref_code,
                        item.test_ref_code,
                        item.examination_ref_code,
                        item.patient_ref_code,
                        item.date_of_examination,
                        item.action_code,
                        item.action_name,
                        item.action_name or item.action_code,
                        item.results_raw,
                        item.results_raw,
                        item.result_num,
                        item.result_num,
                        item.results_raw if item.result_num is None else None,
                        item.unit,
                        item.normal_value_raw,
                        item.abnormal_flag,
                        item.abnormal_direction,
                        item.abnormal_reason,
                        json.dumps(item.raw_payload, ensure_ascii=False),
                        _sha_json(item.raw_payload),
                    ),
                )
            for rx in bundle.prescriptions:
                cur.execute(
                    "INSERT INTO prescriptions (drug_ref_code, examination_ref_code, patient_ref_code, notes, raw_payload, content_sha256) VALUES (%s,%s,%s,%s,%s::jsonb,%s) ON CONFLICT (drug_ref_code) DO UPDATE SET raw_payload = EXCLUDED.raw_payload",
                    (
                        rx.drug_ref_code,
                        rx.examination_ref_code,
                        rx.patient_ref_code,
                        rx.notes,
                        json.dumps(rx.raw_payload, ensure_ascii=False),
                        _sha_json(rx.raw_payload),
                    ),
                )
            for item in bundle.drug_items:
                cur.execute(
                    "INSERT INTO drug_items (drug_item_ref_code, drug_ref_code, examination_ref_code, patient_ref_code, unit_code, unit_name, supplies_code, supplies_name, canonical_drug_name, quantity_raw, quantity_num, uses, raw_payload, content_sha256) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s) ON CONFLICT (drug_item_ref_code) DO UPDATE SET raw_payload = EXCLUDED.raw_payload",
                    (
                        item.drug_item_ref_code,
                        item.drug_ref_code,
                        item.examination_ref_code,
                        item.patient_ref_code,
                        item.unit_code,
                        item.unit_name,
                        item.supplies_code,
                        item.supplies_name,
                        item.supplies_name or item.supplies_code,
                        item.quantity_raw,
                        item.quantity_num,
                        item.uses,
                        json.dumps(item.raw_payload, ensure_ascii=False),
                        _sha_json(item.raw_payload),
                    ),
                )

    def upsert_chunks(self, chunks: list[ClinicalChunk]) -> None:
        with self._connect() as conn, conn.cursor() as cur:
            for chunk in chunks:
                cur.execute(
                    """
                    INSERT INTO clinical_chunks (chunk_ref_code, tenant_id, patient_ref_code, examination_ref_code, chunk_type, source_ref_type, source_ref_code, parent_ref_code, date, is_abnormal, text_for_embedding, text_for_llm, content_sha256, qdrant_point_id)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    ON CONFLICT (chunk_ref_code) DO UPDATE SET text_for_embedding = EXCLUDED.text_for_embedding, text_for_llm = EXCLUDED.text_for_llm, updated_at = now()
                    """,
                    (
                        chunk.chunk_ref_code,
                        chunk.tenant_id,
                        chunk.patient_ref_code,
                        chunk.examination_ref_code,
                        chunk.chunk_type,
                        chunk.source_ref_type,
                        chunk.source_ref_code,
                        chunk.parent_ref_code,
                        chunk.date,
                        chunk.is_abnormal,
                        chunk.text_for_embedding,
                        chunk.text_for_llm,
                        chunk.content_sha256,
                        make_qdrant_point_id(chunk.tenant_id, chunk.chunk_ref_code),
                    ),
                )

    def fetch_chunks(self, chunk_ref_codes: list[str]) -> list[ClinicalChunk]:
        if not chunk_ref_codes:
            return []
        with (
            self._connect() as conn,
            conn.cursor(row_factory=self.psycopg.rows.dict_row) as cur,
        ):
            cur.execute(
                "SELECT * FROM clinical_chunks WHERE chunk_ref_code = ANY(%s)",
                (chunk_ref_codes,),
            )
            rows = cur.fetchall()
        by_ref = {row["chunk_ref_code"]: row for row in rows}
        chunks = []
        for ref in chunk_ref_codes:
            row = by_ref.get(ref)
            if row:
                chunks.append(
                    ClinicalChunk(
                        row["chunk_ref_code"],
                        row["tenant_id"],
                        row["patient_ref_code"],
                        row["examination_ref_code"],
                        row["chunk_type"],
                        row["source_ref_type"],
                        row["source_ref_code"],
                        row["parent_ref_code"],
                        row["date"].isoformat() if row["date"] else None,
                        bool(row["is_abnormal"]),
                        row["text_for_embedding"],
                        row["text_for_llm"],
                        row["content_sha256"],
                    )
                )
        return chunks

    def latest_graph_evidence(
        self, patient_ref_code: str | None, route_plan
    ) -> list[dict[str, Any]]:
        if not patient_ref_code:
            return []
        with (
            self._connect() as conn,
            conn.cursor(row_factory=self.psycopg.rows.dict_row) as cur,
        ):
            cur.execute(
                "SELECT examination_ref_code, date_of_examination, diagnose, summary FROM examinations WHERE patient_ref_code = %s ORDER BY date_of_examination DESC NULLS LAST LIMIT 5",
                (patient_ref_code,),
            )
            return list(cur.fetchall())

    def active_facts(self, patient_ref_code: str) -> list[dict[str, Any]]:
        with (
            self._connect() as conn,
            conn.cursor(row_factory=self.psycopg.rows.dict_row) as cur,
        ):
            cur.execute(
                "SELECT * FROM patient_facts WHERE patient_ref_code = %s AND status = 'active' ORDER BY last_seen_at DESC",
                (patient_ref_code,),
            )
            return list(cur.fetchall())

    def upsert_patient_facts(self, facts: list[FactCandidate]) -> None:
        with self._connect() as conn, conn.cursor() as cur:
            for fact in facts:
                ref = f"FACT:{fact.patient_ref_code}:{hashlib.sha256(fact.normalized_content.encode()).hexdigest()[:12]}"
                cur.execute(
                    "INSERT INTO patient_facts (fact_ref_code, patient_ref_code, fact_type, content, normalized_content, confidence, source_type, source_ref_code, sensitivity, status, raw_payload) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,'active',%s::jsonb) ON CONFLICT (fact_ref_code) DO UPDATE SET last_seen_at = now(), confidence = EXCLUDED.confidence",
                    (
                        ref,
                        fact.patient_ref_code,
                        fact.fact_type,
                        fact.content,
                        fact.normalized_content,
                        fact.confidence,
                        fact.source_type,
                        fact.source_ref_code,
                        fact.sensitivity,
                        json.dumps(fact.__dict__, ensure_ascii=False),
                    ),
                )

    def save_chat_message(
        self,
        session_ref_code: str,
        patient_ref_code: str | None,
        role: str,
        content: str,
    ) -> str:
        message_ref = f"MSG:{hashlib.sha256((session_ref_code + role + content).encode()).hexdigest()[:16]}"
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "INSERT INTO chat_sessions (session_ref_code, patient_ref_code) VALUES (%s,%s) ON CONFLICT (session_ref_code) DO NOTHING",
                (session_ref_code, patient_ref_code),
            )
            cur.execute(
                "INSERT INTO chat_messages (message_ref_code, session_ref_code, patient_ref_code, role, content) VALUES (%s,%s,%s,%s,%s) ON CONFLICT (message_ref_code) DO NOTHING",
                (message_ref, session_ref_code, patient_ref_code, role, content),
            )
        return message_ref
