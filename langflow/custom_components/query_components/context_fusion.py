"""Context Fusion component - merges and deduplicates candidates from all sources."""
from __future__ import annotations

from lfx.custom import Component
from lfx.io import HandleInput, Output
from lfx.schema import Data

from retrieval.context_fusion import fuse_context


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
            input_types=["Data"],
            required=True,
        ),
        HandleInput(
            name="sql_candidates",
            display_name="SQL Candidates",
            info="Candidates from SQL Retriever (optional).",
            input_types=["Data"],
            required=False,
        ),
        HandleInput(
            name="graph_evidence",
            display_name="Graph Evidence",
            info="Evidence from Graph Retriever (optional).",
            input_types=["Data"],
            required=False,
        ),
        HandleInput(
            name="memory_entries",
            display_name="Memory Entries",
            info="Active memories for patient (optional).",
            input_types=["Data"],
            required=False,
        ),
    ]

    outputs = [
        Output(display_name="Fused Context", name="fused_context", method="fuse"),
    ]

    def fuse(self) -> Data:
        def _payload(v):
            if v is None:
                return {}
            if isinstance(v, list) and v:
                v = v[0]
            if hasattr(v, "data") and isinstance(v.data, dict):
                return v.data
            return v if isinstance(v, dict) else {}

        # Vector candidates: built-in QdrantVectorStore emits list[Data],
        # each Data.data = {"text": ..., "chunk_ref_code": ..., ...}.
        vec_raw = self.ranked_candidates
        vector_data = _payload(vec_raw)
        if isinstance(vec_raw, list):
            vector_candidates = [
                item.data if hasattr(item, "data") and isinstance(item.data, dict)
                else (item if isinstance(item, dict) else {})
                for item in vec_raw
            ]
            vector_candidates = [c for c in vector_candidates if c]
        elif isinstance(vector_data.get("text"), str):
            # Single hit wrapped in one Data
            vector_candidates = [vector_data]
        elif isinstance(vector_data.get("data"), list):
            vector_items = vector_data["data"]
            vector_candidates = [
                item if isinstance(item, dict) else {}
                for item in vector_items
            ]
            vector_candidates = [c for c in vector_candidates if c]
        else:
            vector_candidates = []

        def _extract(raw, fallback_key):
            if isinstance(raw, list):
                res = []
                for item in raw:
                    if hasattr(item, "data") and isinstance(item.data, dict):
                        res.append(item.data)
                    elif isinstance(item, dict):
                        res.append(item)
                return res
            payload = _payload(raw)
            items = payload.get(fallback_key, [])
            if isinstance(items, list):
                return [item for item in items if isinstance(item, dict)]
            return []

        sql_candidates = _extract(self.sql_candidates, "candidates")
        graph_evidence = _extract(self.graph_evidence, "evidence")
        memory_entries = _extract(self.memory_entries, "memory")

        fused = fuse_context(sql_candidates, vector_candidates, graph_evidence, memory_entries)
        return Data(data={
            **fused,
            "input_vector": len(vector_candidates),
            "input_sql": len(sql_candidates),
            "input_graph": len(graph_evidence),
            "input_memory": len(memory_entries),
        })
