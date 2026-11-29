"""Context Fusion component - merges candidates from all sources into a single text context."""

from __future__ import annotations

from lfx.custom import Component
from lfx.io import HandleInput, Output
from lfx.schema import DataFrame, Message


class ContextFusionComponent(Component):
    display_name = "Context Fusion"
    description = "Merges candidates from SQL, Vector, Graph, and Memory into a single text block."
    icon = "merge"
    name = "ContextFusionComponent"

    inputs = [
        HandleInput(
            name="ranked_candidates",
            display_name="Vector Candidates",
            info="Vector candidates from Qdrant vector store.",
            input_types=["Data", "DataFrame"],
            required=True,
        ),
        HandleInput(
            name="sql_candidates",
            display_name="SQL Candidates",
            info="Candidates from SQL Retriever (optional).",
            input_types=["Data", "DataFrame"],
            required=False,
        ),
        HandleInput(
            name="graph_evidence",
            display_name="Graph Evidence",
            info="Evidence from Graph Retriever (optional).",
            input_types=["Data", "DataFrame"],
            required=False,
        ),
        HandleInput(
            name="memory_entries",
            display_name="Memory Entries",
            info="Active memories for patient (optional).",
            input_types=["Data", "DataFrame"],
            required=False,
        ),
    ]

    outputs = [
        Output(display_name="Fused Context", name="fused_context", method="fuse"),
    ]

    @staticmethod
    def _row_text(item) -> str:
        """Extract the clinical text from a single row (Data, dict, or Message)."""
        if hasattr(item, "text") and item.text:
            return str(item.text)
        if hasattr(item, "data") and isinstance(item.data, dict):
            return item.data.get("text", "")
        if isinstance(item, dict):
            return item.get("text", "")
        return ""

    @staticmethod
    def _to_text(val) -> str:
        """Get all clinical text content from any handle value.

        DataFrame → 'text' column joined by newline
        list[Data]→ .text / .data['text'] from each entry
        Data      → .text or .data['text']
        """
        if val is None:
            return ""

        if isinstance(val, DataFrame):
            if "text" in val.columns:
                return "\n".join(val["text"].dropna().astype(str))
            return val.to_string(index=False)

        if isinstance(val, list):
            return "\n".join(ContextFusionComponent._row_text(item) for item in val)

        return ContextFusionComponent._row_text(val)

    def fuse(self) -> Message:
        vector = self._to_text(self.ranked_candidates)
        sql = self._to_text(self.sql_candidates)
        graph = self._to_text(self.graph_evidence)
        memory = self._to_text(self.memory_entries)

        sections = []
        if vector:
            sections.append("=== Ngữ cảnh y khoa ===")
            sections.append(vector)
        if sql:
            sections.append("\n=== Dữ liệu cấu trúc ===")
            sections.append(sql)
        if graph:
            sections.append("\n=== Bằng chứng đồ thị ===")
            sections.append(graph)
        if memory:
            sections.append("\n=== Ghi chú đặc biệt ===")
            sections.append(memory)

        text = "\n".join(sections).strip()
        return Message(text=text or "Không có dữ liệu ngữ cảnh.")
