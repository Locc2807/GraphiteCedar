"""Memory Retrieval component - retrieves patient memory entries from PostgreSQL."""
from __future__ import annotations

from lfx.custom import Component
from lfx.io import Output, StrInput
from lfx.schema import DataFrame

from config.config import get_settings
from retrieval.memory_manager import MemoryManager


class MemoryRetrievalComponent(Component):
    display_name = "Memory Retrieval"
    description = "Retrieves stored memory entries for a patient."
    icon = "database"
    name = "MemoryRetrievalComponent"

    inputs = [
        StrInput(
            name="patient_ref_code",
            display_name="Patient Ref Code",
            info="Patient reference code to retrieve memories for.",
            required=False,
            value="",
        ),
    ]

    outputs = [
        Output(display_name="Memory Entries", name="memory_entries", method="retrieve"),
    ]

    def retrieve(self) -> DataFrame:
        patient_ref = self.patient_ref_code or None

        if not patient_ref:
            return DataFrame([])

        settings = get_settings()
        manager = MemoryManager(settings.postgres_dsn)
        entries = manager.get_memory(patient_ref)

        return DataFrame(entries)
