"""PostgreSQL repository matching schemas/postgresql_schema.sql.

Uses psycopg v3 with dict_row row factory for queries returning dicts.
All upserts use ON CONFLICT ... DO UPDATE for idempotency.
"""
from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

from config.models import EntityMention, NormalizedClinicalBundle

logger = logging.getLogger(__name__)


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

    def list_ingestion_runs(
        self, statuses: tuple[str, ...] | list[str] | None = None, limit: int = 50
    ) -> list[dict[str, Any]]:
        """List runs (newest first), optionally filtered by status."""
        sql = "SELECT * FROM ingestion_runs"
        params: list[Any] = []
        if statuses:
            sql += " WHERE status = ANY(%s)"
            params.append(list(statuses))
        sql += " ORDER BY started_at DESC LIMIT %s"
        params.append(int(limit))
        with (
            self._connect() as conn,
            conn.cursor(row_factory=self.psycopg.rows.dict_row) as cur,
        ):
            cur.execute(sql, params)
            return list(cur.fetchall())

    def get_raw_artifact(self, file_ref_code: str) -> dict[str, Any] | None:
        """Return filename, patient_ref_code and raw_json of a stored file."""
        with (
            self._connect() as conn,
            conn.cursor(row_factory=self.psycopg.rows.dict_row) as cur,
        ):
            cur.execute(
                "SELECT file_ref_code, filename, patient_ref_code, raw_json "
                "FROM raw_artifacts WHERE file_ref_code = %s",
                (file_ref_code,),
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
                        blood_pressure_systolic, blood_pressure_diastolic,
                        heart_rate, temperature, breathing_rate,
                        weight, height, bmi,
                        examined_by, examined_by_name, site_code
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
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
                        blood_pressure_systolic = EXCLUDED.blood_pressure_systolic,
                        blood_pressure_diastolic = EXCLUDED.blood_pressure_diastolic,
                        heart_rate = EXCLUDED.heart_rate,
                        temperature = EXCLUDED.temperature,
                        breathing_rate = EXCLUDED.breathing_rate,
                        weight = EXCLUDED.weight,
                        height = EXCLUDED.height,
                        bmi = EXCLUDED.bmi,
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
                        exam.systolic,
                        exam.diastolic,
                        exam.heart_rate,
                        exam.temperature,
                        exam.breathing_rate,
                        exam.weight,
                        exam.height,
                        exam.bmi,
                        raw.get("examined_by"),
                        raw.get("examined_by_name"),
                        raw.get("site_code"),
                    ),
                )

            # Image reports
            for report in bundle.image_reports:
                cur.execute(
                    """
                    INSERT INTO image_reports (
                        image_analyse_ref_code, examination_ref_code,
                        date_of_examination, action_code, action_name,
                        request, summary, image_links
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s::jsonb
                    )
                    ON CONFLICT (image_analyse_ref_code) DO UPDATE SET
                        examination_ref_code = EXCLUDED.examination_ref_code,
                        date_of_examination = EXCLUDED.date_of_examination,
                        action_code = EXCLUDED.action_code,
                        action_name = EXCLUDED.action_name,
                        request = EXCLUDED.request,
                        summary = EXCLUDED.summary,
                        image_links = EXCLUDED.image_links,
                        updated_at = now()
                    """,
                    (
                        report.image_analyse_ref_code,
                        report.examination_ref_code,
                        report.date_of_examination,
                        report.action_code,
                        report.action_name,
                        report.request,
                        report.summary,
                        json.dumps(list(report.image_links or [])),
                    ),
                )

            # Lab panels
            for panel in bundle.lab_panels:
                cur.execute(
                    """
                    INSERT INTO lab_panels (
                        test_ref_code, examination_ref_code,
                        test_code, examination_code, action_code, action_name
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s
                    )
                    ON CONFLICT (test_ref_code) DO UPDATE SET
                        examination_ref_code = EXCLUDED.examination_ref_code,
                        test_code = EXCLUDED.test_code,
                        examination_code = EXCLUDED.examination_code,
                        action_code = EXCLUDED.action_code,
                        action_name = EXCLUDED.action_name,
                        updated_at = now()
                    """,
                    (
                        panel.test_ref_code,
                        panel.examination_ref_code,
                        panel.test_code,
                        panel.examination_code,
                        panel.action_code,
                        panel.action_name,
                    ),
                )

            # Lab items
            for item in bundle.lab_items:
                cur.execute(
                    """
                    INSERT INTO lab_items (
                        test_item_ref_code, test_ref_code, examination_ref_code,
                        date_of_examination, action_code, action_name,
                        canonical_name, result, unit, normal_value
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
                    )
                    ON CONFLICT (test_item_ref_code) DO UPDATE SET
                        test_ref_code = EXCLUDED.test_ref_code,
                        examination_ref_code = EXCLUDED.examination_ref_code,
                        date_of_examination = EXCLUDED.date_of_examination,
                        canonical_name = EXCLUDED.canonical_name,
                        result = EXCLUDED.result,
                        unit = EXCLUDED.unit,
                        normal_value = EXCLUDED.normal_value,
                        updated_at = now()
                    """,
                    (
                        item.test_item_ref_code,
                        item.test_ref_code,
                        item.examination_ref_code,
                        item.date_of_examination,
                        item.action_code,
                        item.action_name,
                        item.canonical_name,
                        item.result,
                        item.unit,
                        item.normal_value,
                    ),
                )

            # Prescriptions
            for rx in bundle.prescriptions:
                cur.execute(
                    """
                    INSERT INTO prescriptions (
                        drug_ref_code, examination_ref_code, notes
                    ) VALUES (%s, %s, %s)
                    ON CONFLICT (drug_ref_code) DO UPDATE SET
                        examination_ref_code = EXCLUDED.examination_ref_code,
                        notes = EXCLUDED.notes,
                        updated_at = now()
                    """,
                    (
                        rx.drug_ref_code,
                        rx.examination_ref_code,
                        rx.notes,
                    ),
                )

            # Drug items
            for item in bundle.drug_items:
                cur.execute(
                    """
                    INSERT INTO drug_items (
                        drug_item_ref_code, drug_ref_code, examination_ref_code,
                        item_order, unit_code, unit_name,
                        supplies_code, supplies_name, canonical_drug_name,
                        quantity, uses
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
                    )
                    ON CONFLICT (drug_item_ref_code) DO UPDATE SET
                        drug_ref_code = EXCLUDED.drug_ref_code,
                        examination_ref_code = EXCLUDED.examination_ref_code,
                        item_order = EXCLUDED.item_order,
                        supplies_name = EXCLUDED.supplies_name,
                        canonical_drug_name = EXCLUDED.canonical_drug_name,
                        quantity = EXCLUDED.quantity,
                        uses = EXCLUDED.uses,
                        updated_at = now()
                    """,
                    (
                        item.drug_item_ref_code,
                        item.drug_ref_code,
                        item.examination_ref_code,
                        item.item_order,
                        item.unit_code,
                        item.unit_name,
                        item.supplies_code,
                        item.supplies_name,
                        item.canonical_drug_name,
                        item.quantity,
                        item.uses,
                    ),
                )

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


