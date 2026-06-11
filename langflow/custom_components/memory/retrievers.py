from __future__ import annotations

from clinical_rag.config import get_settings
from clinical_rag.postgres_repo import PostgresRepository

try:
    from langflow.custom import Component
    from langflow.io import Output, StrInput
except Exception:
    Component = object

    class _Stub:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    Output = _Stub
    StrInput = _Stub


class FactMemoryRetriever(Component):
    display_name = "Fact Memory Retriever"
    name = "FactMemoryRetriever"
    description = "Retrieve active personalization facts for the patient."
    icon = "brain"
    category = "Clinical RAG / Memory"
    inputs = [
        StrInput(
            name="patient_ref_code",
            display_name="Patient Ref Code",
            info="Patient reference code.",
        ),
    ]
    outputs = [Output(display_name="Memory Facts", name="memory_facts", method="run")]

    def run(self, patient_ref_code):
        settings = get_settings()
        repo = PostgresRepository(settings.postgres_dsn)
        return repo.active_facts(patient_ref_code)
