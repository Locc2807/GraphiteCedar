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
        raw_candidates = self.ranked_candidates
        if hasattr(raw_candidates, "data"):
            raw_candidates = raw_candidates.data

        candidates = []
        for item in raw_candidates.get("ranked_candidates", raw_candidates.get("candidates", [])):
            candidates.append(RetrievalCandidate(
                chunk_ref_code=item.get("chunk_ref_code", ""),
                text=item.get("text", ""),
                score=float(item.get("score", 0.0)),
                source=item.get("source", ""),
                metadata=item.get("metadata", {}),
            ))

        graph_evidence = []
        if self.graph_evidence:
            raw_graph = self.graph_evidence
            if hasattr(raw_graph, "data"):
                raw_graph = raw_graph.data
            for item in raw_graph.get("evidence", []):
                graph_evidence.append(GraphEvidence(
                    source=item.get("source", "patient_graph"),
                    examination_ref_code=item.get("examination_ref_code"),
                    text=item.get("text", ""),
                    data=item.get("data", {}),
                ))

        memory_entries = []
        if self.memory_entries:
            raw_mem = self.memory_entries
            if hasattr(raw_mem, "data"):
                raw_mem = raw_mem.data
            for item in raw_mem.get("memory", raw_mem.get("entries", [])):
                memory_entries.append(MemoryEntry(
                    memory_key=item.get("memory_key", ""),
                    memory_value=item.get("memory_value", ""),
                    memory_type=item.get("memory_type", "profile"),
                    confidence=float(item.get("confidence", 1.0)),
                    is_active=bool(item.get("is_active", True)),
                ))

        fused = fuse_context(candidates, [], graph_evidence, memory_entries)
        return Data(data=fused)
