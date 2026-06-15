from clinical_rag.postgres_repo import PostgresRepository
from clinical_rag.config import get_settings
from lfx.custom import Component
from lfx.io import Output, StrInput
from lfx.schema import Data


class FactMemoryRetriever(Component):
    display_name = "Fact Memory Retriever"
    description = "Retrieve fact memory for a patient."
    icon = "brain"

    inputs = [
        StrInput(name="patient_ref_code", display_name="Patient Ref Code", info="Patient reference code."),
    ]

    outputs = [
        Output(display_name="Memory Facts", name="memory_facts", method="retrieve"),
    ]

    def retrieve(self) -> Data:
        settings = get_settings()
        repo = PostgresRepository(settings.postgres_dsn)
        facts = repo.active_facts(self.patient_ref_code)
        return Data(data={"memory_facts": facts})
