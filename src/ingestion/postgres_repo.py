"""PostgreSQL repository matching schemas/postgresql_schema.sql.

Uses psycopg v3 with dict_row row factory for queries returning dicts.
All upserts use ON CONFLICT ... DO UPDATE for idempotency.
"""
from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

from config.models import ClinicalChunk, EntityMention, NormalizedClinicalBundle
from config.qdrant_payload import make_qdrant_point_id

logger = logging.getLogger(__name__)


def _sha_json(payload: Any) -> str:
    """SHA-256 of a JSON-serializable payload for deduplication."""
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


class PostgresRepository:
    """CRUD operations against the clinical Graph RAG PostgreSQL schema."""

    def __init__(self, dsn: str):
        import psycopg

        self.dsn = dsn
        self.psycopg = psycopg

    def _connect(self):
        return self.psycopg.connect(self.dsn)

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------
    def health(self) -> bool:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT 1")
            return cur.fetchone()[0] == 1

    # ------------------------------------------------------------------
    # Raw artifacts
    # ------------------------------------------------------------------
    def save_raw_file(
        self,
        file_ref_code: str,
        filename: str,
        tenant_id: str,
        patient_ref_code: str | None,
        content_sha256: str,
        raw_json: Any,
    ) -> None:
        """Upsert a raw artifact file record."""
        with self._connect() as conn, conn.cursor() as cur:
            if patient_ref_code:
                cur.execute(
                    "INSERT INTO patients (patient_ref_code, tenant_id, last_seen_at) "
                    "VALUES (%s, %s, now()) "
                    "ON CONFLICT (patient_ref_code) DO UPDATE SET last_seen_at = now()",
                    (patient_ref_code, tenant_id),
                )
            cur.execute(
                """
                INSERT INTO raw_artifacts
                    (file_ref_code, tenant_id, patient_ref_code, filename,
                     content_sha256, raw_json, schema_version)
                VALUES (%s, %s, %s, %s, %s, %s::jsonb, '1.0')
                ON CONFLICT (file_ref_code) DO UPDATE SET
                    patient_ref_code = EXCLUDED.patient_ref_code,
                    filename = EXCLUDED.filename,
                    content_sha256 = EXCLUDED.content_sha256,
                    raw_json = EXCLUDED.raw_json,
                    ingested_at = now()
                """,
                (
                    file_ref_code,
                    tenant_id,
                    patient_ref_code,
                    filename,
                    content_sha256,
                    json.dumps(raw_json, ensure_ascii=False),
                ),
            )

    # ------------------------------------------------------------------
    # Ingestion runs
    # ------------------------------------------------------------------
    def create_ingestion_run(
        self,
        ingestion_run_ref_code: str,
        file_ref_code: str,
        status: str = "processing",
    ) -> None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO ingestion_runs
                    (ingestion_run_ref_code, file_ref_code, status, started_at)
                VALUES (%s, %s, %s, now())
                ON CONFLICT (ingestion_run_ref_code) DO UPDATE SET
                    status = EXCLUDED.status,
                    started_at = now(),
                    finished_at = NULL,
                    error_message = NULL,
                    counters = '{}'::jsonb
                """,
                (ingestion_run_ref_code, file_ref_code, status),
            )

    def update_ingestion_run(
        self,
        ingestion_run_ref_code: str,
        status: str,
        error_message: str | None = None,
        counters: dict[str, Any] | None = None,
    ) -> None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "UPDATE ingestion_runs "
                "SET status = %s, error_message = %s, counters = %s::jsonb, "
                "finished_at = now() "
                "WHERE ingestion_run_ref_code = %s",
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

    # ------------------------------------------------------------------
    # Normalized bundle upsert
    # ------------------------------------------------------------------
    def upsert_normalized_bundle(
        self, bundle: NormalizedClinicalBundle, file_ref_code: str
    ) -> None:
        """Upsert patients, examinations, image_reports, lab_panels, lab_items,
        prescriptions, and drug_items in a single transaction."""
        with self._connect() as conn, conn.cursor() as cur:
            # Patient
            cur.execute(
                "INSERT INTO patients (patient_ref_code, tenant_id, last_seen_at) "
                "VALUES (%s, 'default', now()) "
                "ON CONFLICT (patient_ref_code) DO UPDATE SET "
                "last_seen_at = now(), updated_at = now()",
                (bundle.patient_ref_code,),
            )

            # Resolve raw_artifact_id for FK in examinations
            cur.execute(
                "SELECT raw_artifact_id FROM raw_artifacts WHERE file_ref_code = %s",
                (file_ref_code,),
            )
            row = cur.fetchone()
            raw_artifact_id = row[0] if row else None

            # Examinations
            for index, exam in enumerate(bundle.examinations):
                raw = exam.raw_payload
                cur.execute(
                    """
                    INSERT INTO examinations (
                        examination_ref_code, patient_ref_code, raw_artifact_id,
                        file_order, date_of_examination, address,
                        cause_of_examination, pathological, medical_history,
                        diagnose, summary, note,
                        blood_pressure_raw, blood_pressure_systolic,
                        blood_pressure_diastolic, heart_rate_raw, heart_rate_num,
                        temperature_raw, temperature_num, breathing_rate_raw,
                        breathing_rate_num, weight_raw, weight_num, height_raw,
                        height_num, bmi_raw, bmi_num,
                        examined_by, examined_by_name, site_code,
                        raw_payload, content_sha256
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s, %s::jsonb, %s
                    )
                    ON CONFLICT (examination_ref_code) DO UPDATE SET
                        raw_artifact_id = EXCLUDED.raw_artifact_id,
                        file_order = EXCLUDED.file_order,
                        date_of_examination = EXCLUDED.date_of_examination,
                        pathological = EXCLUDED.pathological,
                        medical_history = EXCLUDED.medical_history,
                        diagnose = EXCLUDED.diagnose,
                        summary = EXCLUDED.summary,
                        note = EXCLUDED.note,
                        blood_pressure_raw = EXCLUDED.blood_pressure_raw,
                        blood_pressure_systolic = EXCLUDED.blood_pressure_systolic,
                        blood_pressure_diastolic = EXCLUDED.blood_pressure_diastolic,
                        heart_rate_num = EXCLUDED.heart_rate_num,
                        temperature_num = EXCLUDED.temperature_num,
                        breathing_rate_num = EXCLUDED.breathing_rate_num,
                        weight_num = EXCLUDED.weight_num,
                        height_num = EXCLUDED.height_num,
                        bmi_num = EXCLUDED.bmi_num,
                        raw_payload = EXCLUDED.raw_payload,
                        content_sha256 = EXCLUDED.content_sha256,
                        updated_at = now()
                    """,
                    (
                        exam.examination_ref_code,
                        exam.patient_ref_code,
                        raw_artifact_id,
                        index,
                        exam.date_of_examination,
                        raw.get("address"),
                        raw.get("cause_of_examination"),
                        raw.get("pathological"),
                        raw.get("medical_history"),
                        raw.get("diagnose"),
                        raw.get("summary"),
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

            # Image reports
            for report in bundle.image_reports:
                cur.execute(
                    """
                    INSERT INTO image_reports (
                        image_analyse_ref_code, examination_ref_code,
                        patient_ref_code, date_of_examination, action_code,
                        action_name, request, summary, image_links, raw_payload,
                        content_sha256
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s
                    )
                    ON CONFLICT (image_analyse_ref_code) DO UPDATE SET
                        examination_ref_code = EXCLUDED.examination_ref_code,
                        date_of_examination = EXCLUDED.date_of_examination,
                        action_code = EXCLUDED.action_code,
                        action_name = EXCLUDED.action_name,
                        request = EXCLUDED.request,
                        summary = EXCLUDED.summary,
                        image_links = EXCLUDED.image_links,
                        raw_payload = EXCLUDED.raw_payload,
                        content_sha256 = EXCLUDED.content_sha256,
                        updated_at = now()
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

            # Lab panels
            for panel in bundle.lab_panels:
                cur.execute(
                    """
                    INSERT INTO lab_panels (
                        test_ref_code, examination_ref_code, patient_ref_code,
                        test_code, examination_code, action_code, action_name,
                        raw_payload, content_sha256
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s
                    )
                    ON CONFLICT (test_ref_code) DO UPDATE SET
                        examination_ref_code = EXCLUDED.examination_ref_code,
                        action_code = EXCLUDED.action_code,
                        action_name = EXCLUDED.action_name,
                        raw_payload = EXCLUDED.raw_payload,
                        content_sha256 = EXCLUDED.content_sha256,
                        updated_at = now()
                    """,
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

            # Lab items
            for item in bundle.lab_items:
                cur.execute(
                    """
                    INSERT INTO lab_items (
                        test_item_ref_code, test_ref_code, examination_ref_code,
                        patient_ref_code, date_of_examination, action_code,
                        action_name, canonical_name, result_raw, result_num,
                        result_text, unit, normal_value_raw, abnormal_flag,
                        abnormal_direction, abnormal_reason, raw_payload,
                        content_sha256
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                        %s, %s, %s, %s::jsonb, %s
                    )
                    ON CONFLICT (test_item_ref_code) DO UPDATE SET
                        test_ref_code = EXCLUDED.test_ref_code,
                        examination_ref_code = EXCLUDED.examination_ref_code,
                        date_of_examination = EXCLUDED.date_of_examination,
                        canonical_name = EXCLUDED.canonical_name,
                        result_raw = EXCLUDED.result_raw,
                        result_num = EXCLUDED.result_num,
                        result_text = EXCLUDED.result_text,
                        unit = EXCLUDED.unit,
                        normal_value_raw = EXCLUDED.normal_value_raw,
                        abnormal_flag = EXCLUDED.abnormal_flag,
                        abnormal_direction = EXCLUDED.abnormal_direction,
                        abnormal_reason = EXCLUDED.abnormal_reason,
                        raw_payload = EXCLUDED.raw_payload,
                        content_sha256 = EXCLUDED.content_sha256,
                        updated_at = now()
                    """,
                    (
                        item.test_item_ref_code,
                        item.test_ref_code,
                        item.examination_ref_code,
                        item.patient_ref_code,
                        item.date_of_examination,
                        item.action_code,
                        item.action_name,
                        item.canonical_name,
                        item.result_raw,
                        item.result_num,
                        item.result_raw if item.result_num is None else None,
                        item.unit,
                        item.normal_value_raw,
                        item.abnormal_flag,
                        item.abnormal_direction,
                        item.abnormal_reason,
                        json.dumps(item.raw_payload, ensure_ascii=False),
                        _sha_json(item.raw_payload),
                    ),
                )

            # Prescriptions
            for rx in bundle.prescriptions:
                cur.execute(
                    """
                    INSERT INTO prescriptions (
                        drug_ref_code, examination_ref_code, patient_ref_code,
                        notes, raw_payload, content_sha256
                    ) VALUES (%s, %s, %s, %s, %s::jsonb, %s)
                    ON CONFLICT (drug_ref_code) DO UPDATE SET
                        examination_ref_code = EXCLUDED.examination_ref_code,
                        notes = EXCLUDED.notes,
                        raw_payload = EXCLUDED.raw_payload,
                        content_sha256 = EXCLUDED.content_sha256,
                        updated_at = now()
                    """,
                    (
                        rx.drug_ref_code,
                        rx.examination_ref_code,
                        rx.patient_ref_code,
                        rx.notes,
                        json.dumps(rx.raw_payload, ensure_ascii=False),
                        _sha_json(rx.raw_payload),
                    ),
                )

            # Drug items
            for item in bundle.drug_items:
                cur.execute(
                    """
                    INSERT INTO drug_items (
                        drug_item_ref_code, drug_ref_code, examination_ref_code,
                        patient_ref_code, item_order, unit_code, unit_name,
                        supplies_code, supplies_name, canonical_drug_name,
                        quantity_raw, quantity_num, uses, raw_payload,
                        content_sha256
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                        %s::jsonb, %s
                    )
                    ON CONFLICT (drug_item_ref_code) DO UPDATE SET
                        drug_ref_code = EXCLUDED.drug_ref_code,
                        examination_ref_code = EXCLUDED.examination_ref_code,
                        item_order = EXCLUDED.item_order,
                        supplies_name = EXCLUDED.supplies_name,
                        canonical_drug_name = EXCLUDED.canonical_drug_name,
                        quantity_num = EXCLUDED.quantity_num,
                        uses = EXCLUDED.uses,
                        raw_payload = EXCLUDED.raw_payload,
                        content_sha256 = EXCLUDED.content_sha256,
                        updated_at = now()
                    """,
                    (
                        item.drug_item_ref_code,
                        item.drug_ref_code,
                        item.examination_ref_code,
                        item.patient_ref_code,
                        item.item_order,
                        item.unit_code,
                        item.unit_name,
                        item.supplies_code,
                        item.supplies_name,
                        item.canonical_drug_name,
                        item.quantity_raw,
                        item.quantity_num,
                        item.uses,
                        json.dumps(item.raw_payload, ensure_ascii=False),
                        _sha_json(item.raw_payload),
                    ),
                )

    # ------------------------------------------------------------------
    # Chunks
    # ------------------------------------------------------------------
    def upsert_chunks(self, chunks: list[ClinicalChunk]) -> None:
        """Upsert clinical chunks with deterministic qdrant_point_id."""
        with self._connect() as conn, conn.cursor() as cur:
            for chunk in chunks:
                cur.execute(
                    """
                    INSERT INTO clinical_chunks (
                        chunk_ref_code, tenant_id, patient_ref_code,
                        examination_ref_code, chunk_type, source_ref_type,
                        source_ref_code, parent_ref_code, date, is_abnormal,
                        text_for_embedding, content_sha256, qdrant_point_id
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
                    )
                    ON CONFLICT (chunk_ref_code) DO UPDATE SET
                        text_for_embedding = EXCLUDED.text_for_embedding,
                        content_sha256 = EXCLUDED.content_sha256,
                        qdrant_point_id = EXCLUDED.qdrant_point_id,
                        updated_at = now()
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
        chunks: list[ClinicalChunk] = []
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
                        row["content_sha256"],
                    )
                )
        return chunks

    # ------------------------------------------------------------------
    # Entity mentions + knowledge registry
    # ------------------------------------------------------------------
    def upsert_entity_mentions(self, mentions: list[EntityMention]) -> None:
        """Upsert knowledge_registry entries and entity_mentions rows."""
        if not mentions:
            return
        with self._connect() as conn, conn.cursor() as cur:
            for mention in mentions:
                cur.execute(
                    """
                    INSERT INTO knowledge_registry
                        (entity_key, entity_type, canonical_name, raw_name,
                         source, source_id, status, metadata)
                    VALUES (%s, %s, %s, %s, 'ingestion', %s, 'detected', '{}'::jsonb)
                    ON CONFLICT (entity_key) DO UPDATE SET
                        canonical_name = EXCLUDED.canonical_name,
                        raw_name = EXCLUDED.raw_name,
                        updated_at = now()
                    """,
                    (
                        mention.entity_key,
                        mention.entity_type,
                        mention.canonical_name,
                        mention.raw_name,
                        mention.examination_ref_code,
                    ),
                )
                cur.execute(
                    """
                    INSERT INTO entity_mentions
                        (entity_key, patient_ref_code, examination_ref_code,
                         mention_context, mention_type)
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (entity_key, patient_ref_code, examination_ref_code)
                    DO UPDATE SET
                        mention_context = EXCLUDED.mention_context,
                        mention_type = EXCLUDED.mention_type
                    """,
                    (
                        mention.entity_key,
                        mention.patient_ref_code,
                        mention.examination_ref_code,
                        mention.mention_context,
                        mention.mention_type,
                    ),
                )

    # ------------------------------------------------------------------
    # Memory
    # ------------------------------------------------------------------
    def active_memory(
        self, patient_ref_code: str, memory_type: str
    ) -> list[dict[str, Any]]:
        """Fetch active memory entries for a patient.

        memory_type is 'profile' or 'clinical'.
        """
        table = "memory_profile" if memory_type == "profile" else "memory_clinical"
        with (
            self._connect() as conn,
            conn.cursor(row_factory=self.psycopg.rows.dict_row) as cur,
        ):
            cur.execute(
                f"SELECT memory_key, memory_value, confidence, is_active "
                f"FROM {table} "
                f"WHERE patient_ref_code = %s AND is_active = true "
                f"ORDER BY updated_at DESC",
                (patient_ref_code,),
            )
            return list(cur.fetchall())

    def upsert_memory(
        self,
        patient_ref_code: str,
        memory_key: str,
        memory_value: str,
        memory_type: str,
        confidence: float = 1.0,
    ) -> None:
        """Upsert a memory entry into memory_profile or memory_clinical."""
        table = "memory_profile" if memory_type == "profile" else "memory_clinical"
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"""
                INSERT INTO {table}
                    (patient_ref_code, memory_key, memory_value, confidence,
                     is_active)
                VALUES (%s, %s, %s, %s, true)
                ON CONFLICT (patient_ref_code, memory_key) DO UPDATE SET
                    memory_value = EXCLUDED.memory_value,
                    confidence = EXCLUDED.confidence,
                    is_active = true,
                    updated_at = now()
                """,
                (patient_ref_code, memory_key, memory_value, confidence),
            )

    # ------------------------------------------------------------------
    # Chat
    # ------------------------------------------------------------------
    def save_chat_message(
        self,
        session_ref_code: str,
        patient_ref_code: str | None,
        role: str,
        content: str,
    ) -> str:
        message_ref = (
            f"MSG:{hashlib.sha256((session_ref_code + role + content).encode('utf-8')).hexdigest()[:16]}"
        )
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "INSERT INTO chat_sessions (session_ref_code, patient_ref_code) "
                "VALUES (%s, %s) ON CONFLICT (session_ref_code) DO NOTHING",
                (session_ref_code, patient_ref_code),
            )
            cur.execute(
                "INSERT INTO chat_messages "
                "(message_ref_code, session_ref_code, patient_ref_code, role, content) "
                "VALUES (%s, %s, %s, %s, %s) "
                "ON CONFLICT (message_ref_code) DO NOTHING",
                (message_ref, session_ref_code, patient_ref_code, role, content),
            )
        return message_ref
