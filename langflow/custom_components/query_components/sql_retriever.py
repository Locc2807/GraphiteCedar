"""SQL Retriever component - retrieves structured data from PostgreSQL."""
from __future__ import annotations

from lfx.custom import Component
from lfx.io import HandleInput, Output, StrInput
from lfx.schema import Data, DataFrame

from config.config import get_settings
from retrieval.sql_retriever import SQLRetriever as _SQLRetriever


class SQLRetrieverComponent(Component):
    display_name = "SQL Retriever"
    description = "Retrieves structured clinical data from PostgreSQL based on query analysis."
    icon = "database"
    name = "SQLRetrieverComponent"

    inputs = [
        HandleInput(
            name="analysis",
            display_name="Query Analysis",
            info="QueryAnalysis from Clinical Query Analyzer.",
            input_types=["Data"],
            required=True,
        ),
        StrInput(
            name="patient_ref_code",
            display_name="Patient Ref Code",
            info="Patient reference code (optional).",
            required=False,
            value="",
        ),
    ]

    outputs = [
        Output(display_name="Candidates", name="candidates", method="retrieve"),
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

        # Force SQL retrieval to True for downstream context fusion
        if "retrieval_plan" not in raw or not isinstance(raw["retrieval_plan"], dict):
            raw["retrieval_plan"] = {}
        raw["retrieval_plan"]["sql"] = True

        patient_ref = self.patient_ref_code or raw.get("patient_scope") or None
        settings = get_settings()
        retriever = _SQLRetriever(settings.postgres_dsn)
        candidates = retriever.retrieve(raw, patient_ref)
        return DataFrame(candidates)