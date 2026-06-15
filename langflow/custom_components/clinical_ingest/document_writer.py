"""Clinical document writer: persist raw JSON + normalized bundle to PostgreSQL.

Thin Langflow wrapper around `ingestion.postgres_repo.PostgresRepository`.
Consumes the output of ClinicalDataParser (no parsing logic).
"""
from __future__ import annotations

import logging
from typing import Any

from config.config import get_settings
from ingestion.postgres_repo import PostgresRepository
from lfx.custom import Component
from lfx.io import DataInput, Output
from lfx.schema import Data

logger = logging.getLogger(__name__)


class ClinicalDocumentWriter(Component):
    display_name = "Clinical Document Writer"
    description = (
        "Persist the raw JSON artifact and normalized bundle to PostgreSQL. "
        "Consumes the output of ClinicalDataParser."
    )
    icon = "file-text"

    inputs = [
        DataInput(
            name="parsed_data",
            display_name="Parsed Data",
            info="Output from ClinicalDataParser.",
        ),
    ]

    outputs = [
        Output(
            display_name="Persist Result",
            name="persist_result",
            method="write",
        ),
    ]

    def write(self) -> Data:
        payload: Any = self.parsed_data
        if isinstance(payload, Data):
            payload = payload.data

        if not isinstance(payload, dict) or not payload.get("normalized_bundle"):
            warning = "ClinicalDocumentWriter: missing normalized_bundle in payload."
            logger.warning(warning)
            return Data(data={"warning": warning, "persisted": False})

        bundle = payload["normalized_bundle"]
        file_ref_code = payload.get("file_ref_code")
        patient_ref_code = payload.get("patient_ref_code")
        raw_json = payload.get("raw_json")
        content_sha = payload.get("content_sha256")
        filename = payload.get("filename", "unknown")

        settings = get_settings()

        try:
            repo = PostgresRepository(settings.postgres_dsn)
            repo.save_raw_file(
                file_ref_code=file_ref_code,
                filename=filename,
                tenant_id=settings.tenant_id,
                patient_ref_code=patient_ref_code,
                content_sha256=content_sha,
                raw_json=raw_json,
            )
            repo.upsert_normalized_bundle(bundle, file_ref_code)
        except Exception as exc:
            logger.exception("PostgreSQL persistence failed for %s", filename)
            return Data(
                data={
                    "persisted": False,
                    "error": str(exc),
                    "file_ref_code": file_ref_code,
                    "patient_ref_code": patient_ref_code,
                }
            )

        return Data(
            data={
                "persisted": True,
                "file_ref_code": file_ref_code,
                "patient_ref_code": patient_ref_code,
            }
        )