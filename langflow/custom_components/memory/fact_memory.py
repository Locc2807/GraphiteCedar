from __future__ import annotations

import json

from clinical_rag.clients import OpenAILLMClient
from clinical_rag.config import get_settings
from clinical_rag.facts import fact_candidates_from_llm_json

try:
    from langflow.custom import Component
    from langflow.io import DataInput, Output, StrInput
except Exception:
    Component = object

    class _Stub:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    DataInput = _Stub
    Output = _Stub
    StrInput = _Stub


class FactExtractor(Component):
    display_name = "FactExtractor"
    name = "FactExtractor"
    description = "Extract only explicit stable personalization facts from chat."
    icon = "brain"
    category = "Clinical RAG / Memory"
    inputs = [
        StrInput(
            name="patient_ref_code",
            display_name="Patient Ref Code",
            info="Patient reference code.",
        ),
        DataInput(
            name="chat_messages",
            display_name="Chat Messages",
            info="List of chat message dictionaries.",
        ),
    ]
    outputs = [
        Output(display_name="Fact Candidates", name="fact_candidates", method="run")
    ]

    def run(self, patient_ref_code, chat_messages):
        settings = get_settings()
        llm_client = OpenAILLMClient(
            settings.openai_base_url,
            settings.openai_api_key,
            settings.fact_extractor_model,
        )
        payload = llm_client.complete_json(
            "Extract only durable explicit patient personalization facts as strict JSON with a facts array.",
            json.dumps(chat_messages, ensure_ascii=False),
        )
        return fact_candidates_from_llm_json(
            patient_ref_code, payload, "langflow_message"
        )
