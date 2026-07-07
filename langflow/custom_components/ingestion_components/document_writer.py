"""Document writer: persist raw JSON + normalized bundle to PostgreSQL.

Thin Langflow wrapper around `ingestion.postgres_repo.PostgresRepository`.
Accepts a pre-parsed bundle from NormalizedBundleOutput and raw file data
from a Read File component (for SHA/file_ref_code computation).
"""
from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

from config.config import get_settings
from config.models import (
    DrugItem,
    ImageReport,
    LabItem,
    LabPanel,
    NormalizedClinicalBundle,
    NormalizedExam,
    Prescription,
)
from ingestion.postgres_repo import PostgresRepository
from lfx.custom import Component
from lfx.io import DataInput, Output
from lfx.schema import Data

logger = logging.getLogger(__name__)


class DocumentWriter(Component):
    display_name = "Document Writer"
    description = (
        "Persist raw JSON artifact and normalized bundle to PostgreSQL. "
        "Accepts a pre-parsed bundle from NormalizedBundleOutput and raw "
        "file data from a Read File component (for SHA/file_ref_code)."
    )
    icon = "file-text"

    inputs = [
        DataInput(
            name="bundle_data",
            display_name="Bundle Data",
            input_types=["Message"],
            info="Normalized bundle output from NormalizedBundleOutput component.",
        ),
        DataInput(
            name="file_data",
            display_name="File Data",
            input_types=["Message"],
            info="Raw clinical JSON from a built-in Read File component (for SHA/file_ref_code).",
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

    @staticmethod
    def _bundle_from_dict(data: dict) -> NormalizedClinicalBundle:
        """Reconstruct a NormalizedClinicalBundle from the dict produced by asdict()."""
        return NormalizedClinicalBundle(
            patient_ref_code=data["patient_ref_code"],
            examinations=[NormalizedExam(**e) for e in data.get("examinations", [])],
            image_reports=[ImageReport(**r) for r in data.get("image_reports", [])],
            lab_panels=[LabPanel(**p) for p in data.get("lab_panels", [])],
            lab_items=[LabItem(**i) for i in data.get("lab_items", [])],
            prescriptions=[Prescription(**p) for p in data.get("prescriptions", [])],
            drug_items=[DrugItem(**d) for d in data.get("drug_items", [])],
        )

    def write(self) -> Data:
        # Read pre-parsed bundle from NormalizedBundleOutput
        bundle_dict: dict[str, Any] = self.bundle_data.data["bundle"]
        patient_ref_code = self.bundle_data.data.get("patient_ref_code") or None
        bundle = self._bundle_from_dict(bundle_dict)

        # Compute SHA from raw file bytes (for file_ref_code + save_raw_file)
        file_bytes, filename = self._extract_bytes()
        content_sha = hashlib.sha256(file_bytes).hexdigest()
        file_ref_code = f"FILE:{content_sha[:16]}"

        raw_json = json.dumps(bundle_dict, ensure_ascii=False)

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
