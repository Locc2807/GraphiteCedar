"""Memory Retrieval component - retrieves patient memory entries from PostgreSQL."""
from __future__ import annotations

from lfx.custom import Component
from lfx.io import HandleInput, Output
from lfx.schema import DataFrame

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
            info="QueryAnalysis Data from Query Analyzer.",
            input_types=["Data"],
            required=True,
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

        patient_ref = raw.get("patient_scope") or None

        if not patient_ref:
            return DataFrame([])

        settings = get_settings()
        manager = MemoryManager(settings.postgres_dsn)
        entries = manager.get_memory(patient_ref)

        return DataFrame(entries)
