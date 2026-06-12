from __future__ import annotations

from clinical_rag.abnormal import detect_abnormal

from .base import ThinComponent


class AbnormalLabDetector(ThinComponent):
    display_name = "AbnormalLabDetector"
    category = "Clinical RAG / Ingestion"

    def run(self, result, normal_value):
        return detect_abnormal(result, normal_value)
