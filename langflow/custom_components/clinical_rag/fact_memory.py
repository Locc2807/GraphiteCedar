from __future__ import annotations

from clinical_rag.facts import extract_fact_candidates

from .base import ThinComponent


class FactExtractor(ThinComponent):
    display_name = "FactExtractor"
    category = "Clinical RAG / Memory"

    def run(self, patient_ref_code: str, chat_messages: list[dict]):
        return extract_fact_candidates(patient_ref_code, chat_messages)
