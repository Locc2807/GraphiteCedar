"""Clinical document writer: persist raw JSON + normalized bundle to PostgreSQL.

Thin Langflow wrapper around `ingestion.postgres_repo.PostgresRepository`.
Accepts raw input from a built-in Read File component and handles
JSON parsing + normalization internally.
"""
from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

from config.config import get_settings
from ingestion.postgres_repo import PostgresRepository
from lfx.custom import Component
from lfx.io import DataInput, Output
from lfx.schema import Data
from parsing.normalizer import normalize_bundle
from parsing.parser import parse_clinical_json

logger = logging.getLogger(__name__)


class ClinicalDocumentWriter(Component):
    display_name = "Clinical Document Writer"
    description = (
        "Persist raw JSON artifact and normalized bundle to PostgreSQL. "
        "Accepts raw input from Read File."
    )
    icon = "file-text"

    inputs = [
        DataInput(
            name="file_data",
            display_name="File Data",
            input_types=["Message", "Data"],
            info="Raw clinical JSON from a built-in Read File component.",
        ),
    ]

    outputs = [
        Output(
            display_name="Persist Result",
            name="persist_result",
            method="write",
        ),
    ]

    def _extract_bytes(self) -> tuple[bytes, str]:
        """Unwrap file_data into bytes + filename."""
        payload: Any = self.file_data
        if isinstance(payload, Data):
            payload = payload.data.get("text") or payload.data.get("content") or payload.data

        if isinstance(payload, (bytes, bytearray)):
            file_bytes = bytes(payload)
        elif isinstance(payload, str):
            file_bytes = payload.encode("utf-8")
        elif isinstance(payload, dict):
            file_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        else:
            file_bytes = str(payload).encode("utf-8")

        filename = getattr(self, "filename", None) or "clinical_upload.json"
        return file_bytes, filename

    def write(self) -> Data:
        file_bytes, filename = self._extract_bytes()
        content_sha = hashlib.sha256(file_bytes).hexdigest()
        file_ref_code = f"FILE:{content_sha[:16]}"

        parsed = parse_clinical_json(file_bytes, filename)
        bundle = normalize_bundle(parsed)

        patient_ref_code = bundle.patient_ref_code or None
        raw_json = getattr(parsed, "raw_json", None) or file_bytes.decode("utf-8", errors="replace")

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
