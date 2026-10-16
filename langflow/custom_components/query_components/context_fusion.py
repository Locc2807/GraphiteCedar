"""Context Fusion component - merges and deduplicates candidates from all sources."""
from __future__ import annotations

from lfx.custom import Component
from lfx.io import HandleInput, Output
from lfx.schema import DataFrame, Message

import logging as _logging
from retrieval.context_fusion import fuse_context

_log = _logging.getLogger("context_fusion_debug")


def _extract_records(raw, fallback_key):
    if raw is None:
        return []
    if isinstance(raw, DataFrame):
        return raw.to_dict(orient="records")
    if isinstance(raw, list):
        res = []
        for item in raw:
            if hasattr(item, "data") and isinstance(item.data, dict):
                res.append(item.data)
            elif isinstance(item, dict):
                # Check if this dict is a wrapper (e.g. {"results": [...]})
                # rather than a record itself (which would have "text" key)
                if "text" in item or "chunk_ref_code" in item:
                    res.append(item)
                else:
                    # Unwrap one level — try known wrapper keys
                    for key in [fallback_key, "results", "data", "items"]:
                        inner = item.get(key, [])
                        if isinstance(inner, list) and inner:
                            res.extend([i for i in inner if isinstance(i, dict)])
                            break
        return res
    if hasattr(raw, "data") and isinstance(raw.data, dict):
        payload = raw.data
        for key in [fallback_key, "results", "data", "items"]:
            items = payload.get(key, [])
            if isinstance(items, list) and items:
                return [item for item in items if isinstance(item, dict)]
    if isinstance(raw, dict):
        for key in [fallback_key, "results", "data", "items"]:
            items = raw.get(key, [])
            if isinstance(items, list) and items:
                return [item for item in items if isinstance(item, dict)]
    return []


class ContextFusionComponent(Component):
    display_name = "Context Fusion"
    description = "Merges and deduplicates candidates from SQL, Vector, Graph, and Memory."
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

    def context_builder(self, fused_dict: dict) -> str:
        parts: list[str] = []
        
        clinical_context = fused_dict.get("clinical_context", [])
        if clinical_context:
            parts.append("=== Ngữ cảnh y khoa ===")
            for passage in clinical_context:
                parts.append(str(passage))
                
        structured_data = fused_dict.get("structured_data", [])
        if structured_data:
            parts.append("\n=== Dữ liệu cấu trúc ===")
            for item in structured_data:
                parts.append(str(item))
                
        memory_context = fused_dict.get("memory_context", [])
        if memory_context:
            parts.append("\n=== Ghi chú đặc biệt ===")
            for mem in memory_context:
                parts.append(str(mem))
                
        text = "\n".join(parts).strip()
        return text or "Không có dữ liệu ngữ cảnh."

    def fuse(self) -> Message:
        vector_candidates = _extract_records(self.ranked_candidates, "data")
        _log.warning("CONTEXT_FUSION_DEBUG ranked_candidates type=%s value_repr=%s extracted=%d",
                     type(self.ranked_candidates).__name__,
                     repr(self.ranked_candidates)[:300],
                     len(vector_candidates))
        sql_candidates = _extract_records(self.sql_candidates, "candidates")
        graph_evidence = _extract_records(self.graph_evidence, "evidence")
        memory_entries = _extract_records(self.memory_entries, "memory")

        fused_dict = fuse_context(sql_candidates, vector_candidates, graph_evidence, memory_entries)

        text = self.context_builder(fused_dict)
        return Message(text=text)
