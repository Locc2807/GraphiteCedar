from __future__ import annotations

try:
    from clinical_rag.config import get_settings
    from clinical_rag.postgres_repo import PostgresRepository

    _HAS_CLINICAL_RAG = True
except Exception:
    _HAS_CLINICAL_RAG = False

try:
    from lfx.custom import Component
    from lfx.io import Output, StrInput
except Exception:
    Component = object

    class _Stub:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    Output = _Stub
    StrInput = _Stub


def _unwrap(value):
    if hasattr(value, "data") and isinstance(value.data, dict):
        if "value" in value.data:
            return value.data["value"]
    return value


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

    def run(self):
        if not _HAS_CLINICAL_RAG:
            msg = "clinical_rag package not available"
            raise ImportError(msg)
        patient_ref_code = self.patient_ref_code
        settings = get_settings()
        repo = PostgresRepository(settings.postgres_dsn)
        facts = repo.active_facts(patient_ref_code)
        self.status = f"Retrieved {len(facts)} memory facts"
        return facts
