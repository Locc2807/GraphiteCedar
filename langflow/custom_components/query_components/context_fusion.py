"""Context Fusion component - merges and deduplicates candidates from all sources."""
from __future__ import annotations

from lfx.custom import Component
from lfx.io import HandleInput, Output
from lfx.schema import Data

from retrieval.context_fusion import fuse_context, RetrievalCandidate, GraphEvidence, MemoryEntry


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
            input_types=["Data", "JSON"],
            required=True,
        ),
        HandleInput(
            name="sql_candidates",
            display_name="SQL Candidates",
            info="Candidates from SQL Retriever (optional).",
            input_types=["Data", "JSON"],
            required=False,
        ),
        HandleInput(
            name="graph_evidence",
            display_name="Graph Evidence",
            info="Evidence from Graph Retriever (optional).",
            input_types=["Data", "JSON"],
            required=False,
        ),
        HandleInput(
            name="memory_entries",
            display_name="Memory Entries",
            info="Active memories for patient (optional).",
            input_types=["Data", "JSON"],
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
                RetrievalCandidate(
                    chunk_ref_code=item.data.get("chunk_ref_code", item.data.get("id", "")),
                    text=item.data.get("text", ""),
                    score=float(item.data.get("score", 0.0)),
                    source=item.data.get("source", "vector"),
                    metadata={k: v for k, v in item.data.items() if k not in ("text", "chunk_ref_code", "score", "id")},
                )
                for item in vec_raw
                if hasattr(item, "data") and isinstance(item.data, dict)
            ]
        elif isinstance(vector_data.get("text"), str):
            # Single hit wrapped in one Data
            vector_candidates = [
                RetrievalCandidate(
                    chunk_ref_code=vector_data.get("chunk_ref_code", vector_data.get("id", "")),
                    text=vector_data.get("text", ""),
                    score=float(vector_data.get("score", 0.0)),
                    source=vector_data.get("source", "vector"),
                    metadata={k: v for k, v in vector_data.items() if k not in ("text", "chunk_ref_code", "score", "id")},
                )
            ]
        elif isinstance(vector_data.get("data"), list):
            vector_items = vector_data["data"]
            vector_candidates = [
                RetrievalCandidate(
                    chunk_ref_code=item.get("chunk_ref_code", item.get("id", "")),
                    text=item.get("text", ""),
                    score=float(item.get("score", 0.0)),
                    source=item.get("source", "vector"),
                    metadata=item.get("metadata", {}),
                )
                for item in vector_items
                if isinstance(item, dict)
            ]
        else:
            vector_candidates = []

        # SQL candidates: shape {"candidates": [...]}; dedup by chunk_ref_code.
        sql_data = _payload(self.sql_candidates)
        sql_items = sql_data.get("candidates", [])
        seen = {c.chunk_ref_code for c in vector_candidates if c.chunk_ref_code}
        sql_candidates = []
        for item in sql_items:
            if not isinstance(item, dict):
                continue
            ref = item.get("chunk_ref_code", "")
            if ref and ref in seen:
                continue
            sql_candidates.append(
                RetrievalCandidate(
                    chunk_ref_code=ref,
                    text=item.get("text", ""),
                    score=float(item.get("score", 0.0)),
                    source=item.get("source", "sql"),
                    metadata=item.get("metadata", {}),
                )
            )
            if ref:
                seen.add(ref)

        # Graph evidence: shape {"evidence": [...]}.
        graph_data = _payload(self.graph_evidence)
        graph_entries = graph_data.get("evidence", [])
        graph_evidence = [
            GraphEvidence(
                source=ev.get("source", "patient_graph"),
                examination_ref_code=ev.get("examination_ref_code"),
                text=ev.get("text", ""),
                data=ev.get("data", {}),
            )
            for ev in graph_entries
            if isinstance(ev, dict)
        ]

        # Memory: MemoryRetrieval emits {"memory": [...]}.
        mem_data = _payload(self.memory_entries)
        mem_entries = mem_data.get("memory", [])
        memory_entries = [
            MemoryEntry(
                memory_key=entry.get("memory_key", ""),
                memory_value=entry.get("memory_value", ""),
                memory_type=entry.get("memory_type", "profile"),
                confidence=float(entry.get("confidence", 1.0)),
                is_active=bool(entry.get("is_active", True)),
            )
            for entry in mem_entries
            if isinstance(entry, dict)
        ]

        fused = fuse_context(sql_candidates, vector_candidates, graph_evidence, memory_entries)
        return Data(data={
            **fused,
            "input_vector": len(vector_candidates),
            "input_sql": len(sql_candidates),
            "input_graph": len(graph_evidence),
            "input_memory": len(memory_entries),
        })
