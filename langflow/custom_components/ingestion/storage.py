from __future__ import annotations

import hashlib
import json

try:
    from clinical_rag.config import get_settings
    from clinical_rag.postgres_repo import PostgresRepository

    _HAS_CLINICAL_RAG = True
except Exception:
    _HAS_CLINICAL_RAG = False

try:
    from lfx.custom import Component
    from lfx.io import DataInput, Output, StrInput
except Exception:
    Component = object

    class _Stub:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    DataInput = _Stub
    Output = _Stub
    StrInput = _Stub


def _unwrap(value):
    if hasattr(value, "data") and isinstance(value.data, dict):
        if "value" in value.data:
            return value.data["value"]
    return value


class PostgresRawFileWriter(Component):
    display_name = "Postgres Raw File Writer"
    name = "PostgresRawFileWriter"
    description = "Store raw JSON and initialize ingestion run."
    icon = "database"
    category = "Clinical RAG / Ingestion"
    inputs = [
        DataInput(
            name="parsed_file",
            display_name="Parsed File",
            info="Parsed clinical file object.",
        ),
    ]
    outputs = [
        Output(display_name="File Ref Code", name="file_ref_code", method="run"),
        Output(
            display_name="Ingestion Run Ref Code",
            name="ingestion_run_ref_code",
            method="run",
        ),
    ]

    def run(self):
        if not _HAS_CLINICAL_RAG:
            msg = "clinical_rag package not available"
            raise ImportError(msg)
        parsed_file = _unwrap(self.parsed_file)
        settings = get_settings()
        repo = PostgresRepository(settings.postgres_dsn)
        raw_json = parsed_file.raw_json
        content_sha256 = hashlib.sha256(
            json.dumps(raw_json, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
        file_ref_code = f"FILE:{content_sha256[:16]}"
        tenant_id = settings.tenant_id
        patient_ref_code = (
            parsed_file.examinations[0].patient_ref_code
            if parsed_file.examinations
            else None
        )
        repo.save_raw_file(
            file_ref_code=file_ref_code,
            filename=parsed_file.filename,
            tenant_id=tenant_id,
            patient_ref_code=patient_ref_code,
            content_sha256=content_sha256,
            raw_json=raw_json,
        )
        ingestion_run_ref_code = f"RUN:{file_ref_code}"
        repo.create_ingestion_run(ingestion_run_ref_code, file_ref_code)
        self.status = f"Saved raw file {file_ref_code}"
        return {
            "file_ref_code": file_ref_code,
            "ingestion_run_ref_code": ingestion_run_ref_code,
        }


class PostgresClinicalUpserter(Component):
    display_name = "Postgres Clinical Upserter"
    name = "PostgresClinicalUpserter"
    description = "Upsert patients, examinations, image_reports, lab_panels, lab_items, prescriptions, drug_items."
    icon = "database"
    category = "Clinical RAG / Ingestion"
    inputs = [
        DataInput(
            name="normalized_bundle",
            display_name="Normalized Bundle",
            info="Normalized clinical bundle.",
        ),
        StrInput(
            name="file_ref_code",
            display_name="File Ref Code",
            info="File reference code from Postgres Raw File Writer.",
        ),
        StrInput(
            name="ingestion_run_ref_code",
            display_name="Ingestion Run Ref Code",
            info="Reference code for the ingestion run.",
            required=False,
        ),
    ]
    outputs = [
        Output(
            display_name="Postgres Upsert Report",
            name="postgres_upsert_report",
            method="run",
        )
    ]

    def run(self):
        if not _HAS_CLINICAL_RAG:
            msg = "clinical_rag package not available"
            raise ImportError(msg)
        normalized_bundle = _unwrap(self.normalized_bundle)
        file_ref_code = _unwrap(self.file_ref_code)
        settings = get_settings()
        repo = PostgresRepository(settings.postgres_dsn)
        repo.upsert_normalized_bundle(normalized_bundle, file_ref_code)
        self.status = f"Upserted bundle for {normalized_bundle.patient_ref_code}"
        return {
            "upserted": True,
            "bundle_patient_ref_code": normalized_bundle.patient_ref_code,
        }


class PostgresChunkFetcher(Component):
    display_name = "Postgres Chunk Fetcher"
    name = "PostgresChunkFetcher"
    description = "Fetch full text_for_llm and metadata from PostgreSQL."
    icon = "database"
    category = "Clinical RAG / Query"
    inputs = [
        DataInput(
            name="chunk_ref_codes",
            display_name="Chunk Ref Codes",
            info="List of chunk reference codes to fetch.",
        ),
    ]
    outputs = [Output(display_name="Chunks", name="chunks", method="run")]

    def run(self):
        if not _HAS_CLINICAL_RAG:
            msg = "clinical_rag package not available"
            raise ImportError(msg)
        chunk_ref_codes = _unwrap(self.chunk_ref_codes)
        settings = get_settings()
        repo = PostgresRepository(settings.postgres_dsn)
        chunks = repo.fetch_chunks(chunk_ref_codes)
        self.status = f"Fetched {len(chunks)} chunks"
        return chunks
