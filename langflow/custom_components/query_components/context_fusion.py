"""Context Fusion component - merges and deduplicates candidates from all sources."""
from __future__ import annotations

from lfx.custom import Component
from lfx.io import HandleInput, Output
from lfx.schema import Data

from retrieval.context_fusion import fuse_context, RetrievalCandidate, GraphEvidence, MemoryEntry

from query_components._normalize import normalize_candidates, normalize_evidence, normalize_memory_entries


class ContextFusionComponent(Component):
    display_name = "Context Fusion"
    description = "Merges and deduplicates candidates from SQL, Vector, Graph, and Memory."
    icon = "merge"
    name = "ContextFusionComponent"

    inputs = [
        HandleInput(
            name="ranked_candidates",
            display_name="Ranked Candidates",
            info="Reranked candidates from Clinical Reranker.",
            input_types=["Data", "JSON"],
            required=True,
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
        ranked = normalize_candidates(self.ranked_candidates)
        candidates = [
            RetrievalCandidate(
                chunk_ref_code=item.get("chunk_ref_code", ""),
                text=item.get("text", ""),
                score=float(item.get("score", 0.0)),
                source=item.get("source", ""),
                metadata=item.get("metadata", {}),
            )
            for item in ranked
        ]

        graph_entries = normalize_evidence(self.graph_evidence)
        graph_evidence = [
            GraphEvidence(
                source=ev.get("source", "patient_graph"),
                examination_ref_code=ev.get("examination_ref_code"),
                text=ev.get("text", ""),
                data=ev.get("data", {}),
            )
            for ev in graph_entries
        ]

        mem_entries = normalize_memory_entries(self.memory_entries)
        memory_entries = [
            MemoryEntry(
                memory_key=entry.get("memory_key", ""),
                memory_value=entry.get("memory_value", ""),
                memory_type=entry.get("memory_type", "profile"),
                confidence=float(entry.get("confidence", 1.0)),
                is_active=bool(entry.get("is_active", True)),
            )
            for entry in mem_entries
        ]

        fused = fuse_context(candidates, [], graph_evidence, memory_entries)
        return Data(data={
            **fused,
            "input_candidates": len(candidates),
            "input_graph": len(graph_evidence),
            "input_memory": len(memory_entries),
        })