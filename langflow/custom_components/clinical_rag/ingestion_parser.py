from __future__ import annotations

from clinical_rag.parser import parse_clinical_json

from .base import ThinComponent


class ClinicalJsonParser(ThinComponent):
    display_name = "ClinicalJsonParser"
    category = "Clinical RAG / Ingestion"

    def run(self, file_bytes: bytes, filename: str):
        return parse_clinical_json(file_bytes, filename)
