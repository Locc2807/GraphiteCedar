"""Clinical document writer: parse + normalize + persist to PostgreSQL.

Thin Langflow wrapper around `parsing.parser.parse_clinical_json`,
`parsing.normalizer.normalize_bundle`, and `ingestion.postgres_repo.PostgresRepository`.
"""
from __future__ import annotations

import hashlib
import logging
from typing import Any

from config.config import get_settings
from ingestion.postgres_repo import PostgresRepository
from lfx.custom import Component
from lfx.io import DataInput, Output, StrInput
from lfx.schema import Data
from parsing.normalizer import normalize_bundle
from parsing.parser import parse_clinical_json

logger = logging.getLogger(__name__)


class ClinicalDocumentWriter(Component):
    display_name = "Clinical Document Writer"
    description = (
        "Parse a clinical JSON file, normalize it into a NormalizedClinicalBundle, "
        "and persist the raw artifact + normalized bundle to PostgreSQL."
    )
    icon = "file-text"

    inputs = [
        DataInput(
            name="file_data",
            display_name="File Data",
            input_types=["Message", "Data"],
            info="Raw clinical JSON from a Read File component. Accepts Message (from Read File) or Data.",
        ),
        StrInput(
            name="filename",
            display_name="Filename",
            info="Original filename of the clinical JSON file.",
            required=False,
        ),
    ]

    outputs = [
        Output(
            display_name="Normalized Bundle",
            name="normalized_bundle",
            method="write",
        ),
    ]

    def write(self) -> Data:
        # Unwrap the Data payload from the upstream Read File component.
        payload: Any = self.file_data
        if isinstance(payload, Data):
            payload = payload.data.get("text") or payload.data.get("content") or payload.data
        if isinstance(payload, (bytes, bytearray)):
            file_bytes = bytes(payload)
        elif isinstance(payload, str):
            file_bytes = payload.encode("utf-8")
        elif isinstance(payload, dict):
            import json as _json

            file_bytes = _json.dumps(payload, ensure_ascii=False).encode("utf-8")
        else:
            # Fall back to stringifying.
            file_bytes = str(payload).encode("utf-8")

        filename = self.filename or "clinical_upload.json"

        try:
            parsed = parse_clinical_json(file_bytes, filename)
        except Exception as exc:
            logger.exception("parse_clinical_json failed for %s", filename)
            return Data(data={"error": f"parse_failed: {exc}", "normalized_bundle": None})

        try:
            bundle = normalize_bundle(parsed)
        except Exception as exc:
            logger.exception("normalize_bundle failed for %s", filename)
            return Data(data={"error": f"normalize_failed: {exc}", "normalized_bundle": None})

        # Persist raw artifact + normalized bundle to PostgreSQL (source of truth).
        settings = get_settings()
        content_sha = hashlib.sha256(file_bytes).hexdigest()
        file_ref_code = f"FILE:{content_sha[:16]}"
        patient_ref_code = bundle.patient_ref_code or None

        try:
            repo = PostgresRepository(settings.postgres_dsn)
            repo.save_raw_file(
                file_ref_code=file_ref_code,
                filename=filename,
                tenant_id=settings.tenant_id,
                patient_ref_code=patient_ref_code,
                content_sha256=content_sha,
                raw_json=parsed.raw_json,
            )
            repo.upsert_normalized_bundle(bundle, file_ref_code)
        except Exception as exc:
            logger.exception("PostgreSQL persistence failed for %s", filename)
            # Still return the bundle so downstream components can proceed.
            return Data(
                data={
                    "normalized_bundle": bundle,
                    "file_ref_code": file_ref_code,
                    "patient_ref_code": patient_ref_code,
                    "warning": f"postgres_persist_failed: {exc}",
                }
            )

        return Data(
            data={
                "normalized_bundle": bundle,
                "file_ref_code": file_ref_code,
                "patient_ref_code": patient_ref_code,
            }
        )