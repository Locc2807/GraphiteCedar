"""Query Fusion - builds DataFrame of search query variants for multi-query vector search."""
from __future__ import annotations

from lfx.custom import Component
from lfx.io import HandleInput, Output
from lfx.schema import DataFrame, Message


class QueryFusionComponent(Component):
    display_name = "Query Fusion"
    description = "Fuses query rewriting and HYDE docs into a DataFrame of search query variants."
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
        Output(display_name="Search Queries", name="search_queries", method="build_table"),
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
        self._rows: list[dict] = []
        analysis = self._payload(self.analysis)
        original = self._query_text(self.original_query)

        self._rows.append({"query": original, "type": "original", "text": original})

        if analysis.get("need_rewrite"):
            rewritten = analysis.get("rewritten_query", "")
            if rewritten:
                self._rows.append({"query": rewritten, "type": "rewritten", "text": rewritten})

        if analysis.get("need_hyde"):
            hyde = analysis.get("hyde_document", "")
            if hyde:
                self._rows.append({"query": hyde, "type": "hyde", "text": hyde})

        return DataFrame(self._rows)
