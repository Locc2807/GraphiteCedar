from __future__ import annotations

from clinical_rag.config import get_settings
from clinical_rag.postgres_repo import PostgresRepository

try:
    from ..base import Output, StrInput, ThinComponent
except ImportError:
    from base import Output, StrInput, ThinComponent


class FactMemoryRetriever(ThinComponent):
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
