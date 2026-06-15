"""Clinical chunk builder: turn raw file data into ClinicalChunks.

Thin Langflow wrapper around `ingestion.chunks.build_chunks`.
Also converts chunks into Qdrant-compatible Data docs for the built-in Qdrant component.
Parses + normalizes input internally.
"""
from __future__ import annotations

import json
import logging
from typing import Any

from ingestion.chunks import build_chunks
from lfx.custom import Component
from lfx.io import DataInput, Output
from lfx.schema import Data
from parsing.normalizer import normalize_bundle
from parsing.parser import parse_clinical_json

logger = logging.getLogger(__name__)


class ClinicalChunkBuilder(Component):
    display_name = "Clinical Chunk Builder"
    description = "Build clinical chunks from raw file data. Parses + normalizes internally."
    icon = "layers"
    group_outputs = True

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
            display_name="Chunks",
            name="chunks",
            method="build_chunks",
        ),
        Output(
            display_name="Qdrant Docs",
            name="qdrant_docs",
            method="build_qdrant_docs",
        ),
    ]

    def _get_bundle(self) -> Any | None:
        try:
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

            parsed = parse_clinical_json(file_bytes, "clinical_upload.json")
            return normalize_bundle(parsed)
        except Exception:
            logger.exception("Failed to parse + normalize file data")
            return None

    def build_chunks(self) -> Data:
        bundle = self._get_bundle()
        if bundle is None:
            logger.warning("Chunk builder received an empty bundle.")
            return Data(data={"chunks": []})

        try:
            chunks = build_chunks(bundle)
        except Exception as exc:
            logger.exception("build_chunks failed")
            return Data(data={"chunks": [], "error": str(exc)})

        return Data(data={"chunks": chunks})

    def build_qdrant_docs(self) -> list[Data]:
        """Convert chunks to Data docs for the built-in Qdrant component.

        Each Data uses `text` as the text_key so `to_lc_document()` maps it
        to langchain Document.page_content, and the remaining fields become metadata.
        """
        bundle = self._get_bundle()
        if bundle is None:
            logger.warning("Qdrant docs builder received an empty bundle.")
            return []

        try:
            chunks = build_chunks(bundle)
        except Exception:
            logger.exception("build_chunks failed for Qdrant docs")
            return []

        docs: list[Data] = []
        for chunk in chunks:
            docs.append(
                Data(
                    data={
                        "text": chunk.text_for_embedding,
                        "chunk_ref_code": chunk.chunk_ref_code,
                        "tenant_id": chunk.tenant_id,
                        "patient_ref_code": chunk.patient_ref_code,
                        "examination_ref_code": chunk.examination_ref_code or "",
                        "chunk_type": chunk.chunk_type,
                        "source_ref_type": chunk.source_ref_type,
                        "source_ref_code": chunk.source_ref_code,
                        "parent_ref_code": chunk.parent_ref_code or "",
                        "date": chunk.date or "",
                        "is_abnormal": str(chunk.is_abnormal),
                        "content_sha256": chunk.content_sha256,
                    }
                )
            )

        return docs