"""Query Fusion - builds DataFrame of search query variants for multi-query vector search."""

from __future__ import annotations

from lfx.custom import Component
from lfx.io import HandleInput, Output
from lfx.schema import DataFrame, Message


class QueryFusionComponent(Component):
    display_name = "Query Fusion"
    description = (
        "Fuses query rewriting and HYDE docs into a DataFrame of search query variants."
    )
    icon = "merge"
    name = "QueryFusionComponent"

    inputs = [
        HandleInput(
            name="analysis",
            display_name="Query Analysis",
            info="Data output from QueryAnalyzerComponent.",
            input_types=["Data"],
            required=True,
        ),
        HandleInput(
            name="original_query",
            display_name="User Query",
            info="Message output from ChatInput.",
            input_types=["Message"],
            required=True,
        ),
    ]

    outputs = [
        Output(
            display_name="Search Queries", name="search_queries", method="build_table"
        ),
    ]

    def _payload(self, v) -> dict:
        if v is None:
            return {}
        if isinstance(v, list) and v:
            v = v[0]
        if hasattr(v, "data") and isinstance(v.data, dict):
            return v.data
        return v if isinstance(v, dict) else {}

    def _query_text(self, v) -> str:
        if isinstance(v, Message):
            return v.text
        if hasattr(v, "data") and isinstance(v.data, dict):
            return v.data.get("text", str(v))
        return str(v)

    def build_table(self) -> DataFrame:
        analysis = self._payload(self.analysis)
        original = self._query_text(self.original_query)

        rows: list[dict] = []
        seen: set[str] = set()

        def add_query(query_type: str, text: str):
            text = (text or "").strip()
            if not text:
                return
            if text in seen:
                return
            seen.add(text)
            rows.append(
                {
                    "type": query_type,
                    "text": text,
                }
            )

        add_query("original", original)
        add_query("rewritten", analysis.get("rewritten_query", ""))
        add_query("hyde", analysis.get("hyde_document", ""))

        return DataFrame(rows)
