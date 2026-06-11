"""Context fusion: merge, deduplicate, and rank candidates from all sources."""
from __future__ import annotations

from typing import Any

from config.models import GraphEvidence, MemoryEntry, RetrievalCandidate


def fuse_context(
    sql_candidates: list[RetrievalCandidate],
    vector_candidates: list[RetrievalCandidate],
    graph_evidence: list[GraphEvidence],
    memory_entries: list[MemoryEntry],
    top_k: int = 10,
) -> dict[str, Any]:
    """Merge all sources, deduplicate by chunk_ref_code, sort by score.

    Returns a dict with:
    - clinical_context: list of text passages (from vector + sql + graph)
    - structured_data: list of dict results from SQL/graph
    - memory_context: list of memory values
    - all_candidates: merged list of RetrievalCandidate
    """
    merged: list[RetrievalCandidate] = []
    seen_refs: set[str] = set()

    # Vector candidates first (they carry similarity scores).
    for cand in vector_candidates:
        key = cand.chunk_ref_code or cand.text[:64]
        if key in seen_refs:
            continue
        seen_refs.add(key)
        merged.append(cand)

    # SQL candidates next.
    for cand in sql_candidates:
        key = cand.chunk_ref_code or cand.text[:64]
        if key in seen_refs:
            continue
        seen_refs.add(key)
        merged.append(cand)

    # Convert graph evidence to candidates for unified ranking.
    for ev in graph_evidence:
        key = ev.examination_ref_code or ev.text[:64]
        if key in seen_refs:
            continue
        seen_refs.add(key)
        merged.append(
            RetrievalCandidate(
                chunk_ref_code=key,
                text=ev.text,
                score=0.5,  # graph evidence has no similarity score; neutral default
                source=ev.source,
                metadata=ev.data,
            )
        )

    # Sort by score descending; stable sort preserves source priority on ties.
    merged.sort(key=lambda c: c.score, reverse=True)
    merged = merged[:top_k]

    clinical_context: list[str] = [c.text for c in merged]
    structured_data: list[dict[str, Any]] = [
        {"source": c.source, "chunk_ref_code": c.chunk_ref_code, "metadata": c.metadata}
        for c in merged
        if c.source in ("sql", "patient_graph", "knowledge_graph")
    ]
    memory_context: list[str] = [
        f"{m.memory_key}: {m.memory_value}" for m in memory_entries if m.is_active
    ]

    return {
        "clinical_context": clinical_context,
        "structured_data": structured_data,
        "memory_context": memory_context,
        "all_candidates": merged,
    }