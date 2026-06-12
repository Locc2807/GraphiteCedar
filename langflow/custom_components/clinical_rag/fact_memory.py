from __future__ import annotations

import json

from clinical_rag.facts import fact_candidates_from_llm_json

from .base import ThinComponent


class FactExtractor(ThinComponent):
    display_name = "FactExtractor"
    category = "Clinical RAG / Memory"

    def run(self, llm_client, patient_ref_code: str, chat_messages: list[dict], source_ref_code: str = "langflow_message"):
        payload = llm_client.complete_json(
            "Extract only durable explicit patient personalization facts as strict JSON with a facts array.",
            json.dumps(chat_messages, ensure_ascii=False),
        )
        return fact_candidates_from_llm_json(patient_ref_code, payload, source_ref_code)
