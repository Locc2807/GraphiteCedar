from clinical_rag.clients import OpenAILLMClient
from clinical_rag.config import get_settings
from clinical_rag.facts import extract_fact_candidates
from lfx.custom import Component
from lfx.io import DataInput, Output, StrInput
from lfx.schema import Data


class FactExtractor(Component):
    display_name = "Fact Extractor"
    description = "Extract facts from chat messages."
    icon = "brain"

    inputs = [
        StrInput(name="patient_ref_code", display_name="Patient Ref Code", info="Patient reference code."),
        DataInput(name="chat_messages", display_name="Chat Messages", info="List of chat messages."),
    ]

    outputs = [
        Output(display_name="Fact Candidates", name="fact_candidates", method="extract"),
    ]

    def extract(self) -> Data:
        messages = self.chat_messages
        if isinstance(messages, Data):
            messages = messages.data.get("chat_messages")
        settings = get_settings()
        client = OpenAILLMClient(settings.openai_base_url, settings.openai_api_key, settings.fact_extractor_model)
        facts_json = client.complete_json("Extract facts from these messages:", str(messages))
        facts = extract_fact_candidates(self.patient_ref_code, facts_json)
        return Data(data={"fact_candidates": facts})
