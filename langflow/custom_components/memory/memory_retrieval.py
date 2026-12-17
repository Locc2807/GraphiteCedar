"""Memory Retrieval component - retrieves patient memory entries from PostgreSQL."""

from __future__ import annotations

from lfx.custom import Component
from lfx.io import HandleInput, Output, StrInput
from lfx.schema import Data, DataFrame

from config.config import get_settings
from retrieval.memory_manager import MemoryManager


class MemoryRetrievalComponent(Component):
    display_name = "Memory Retrieval"
    description = "Retrieves stored memory entries for a patient."
    icon = "database"
    name = "MemoryRetrievalComponent"

    inputs = [
        HandleInput(
            name="analysis",
            display_name="Query Analysis",
            info="QueryAnalysis from Query Analyzer.",
            input_types=["Data"],
            required=True,
        ),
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
        raw = {}
        val = self.analysis
        if val is not None:
            if isinstance(val, list) and val:
                val = val[0]
            if hasattr(val, "data") and isinstance(val.data, dict):
                raw = val.data
            elif isinstance(val, dict):
                raw = val

        if not raw:
            return DataFrame([])

        patient_ref = raw.get("patient_scope") or ""

        if not patient_ref:
            return DataFrame([])

        settings = get_settings()
        manager = MemoryManager(settings.postgres_dsn)
        entries = manager.get_memory(patient_ref)

        return DataFrame([Data(data=entry) for entry in entries])
