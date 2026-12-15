"""Context fusion: merge, deduplicate, and rank candidates from all sources."""
from __future__ import annotations

from typing import Any


def fuse_context(
    sql_candidates: list[dict],
    vector_candidates: list[dict],
    graph_evidence: list[dict],
    memory_entries: list[dict],
    top_k: int = 10,
) -> dict[str, Any]:
    """Merge all sources, deduplicate by chunk_ref_code, sort by score.

    Returns a dict with:
    - clinical_context: list of text passages (from vector + sql + graph)
    - structured_data: list of dict results from SQL/graph
    - memory_context: list of memory values
    - all_candidates: merged list of dicts
    """
    merged: list[dict] = []
    seen_refs: set[str] = set()

    # Vector candidates first (they carry similarity scores).
    for cand in vector_candidates:
        key = cand.get("chunk_ref_code") or cand.get("text", "")[:64]
        if key in seen_refs:
            continue
        seen_refs.add(key)
        merged.append(cand)

    # SQL candidates next.
    for cand in sql_candidates:
        key = cand.get("chunk_ref_code") or cand.get("text", "")[:64]
        if key in seen_refs:
            continue
        seen_refs.add(key)
        merged.append(cand)

    # Graph evidence: pre-built dicts come from graph_retriever.
    for ev in graph_evidence:
        key = ev.get("examination_ref_code") or ev.get("text", "")[:64]
        if key in seen_refs:
            continue
        seen_refs.add(key)
        merged.append(ev)

    # Sort by score descending; stable sort preserves source priority on ties.
    merged.sort(key=lambda c: c.get("score", 0.0), reverse=True)
    merged = merged[:top_k]

    clinical_context: list[str] = [c.get("text", "") for c in merged]
    structured_data: list[dict[str, Any]] = [
        {
            "source": c.get("source"),
            "chunk_ref_code": c.get("chunk_ref_code"),
            "metadata": c.get("metadata", {}),
        }
        for c in merged
        if c.get("source") in ("sql", "patient_graph")
    ]
    memory_context: list[str] = [
        f"{m.get('memory_key', '')}: {m.get('memory_value', '')}"
        for m in memory_entries
        if m.get("is_active", True)
    ]

    return {
        "clinical_context": clinical_context,
        "structured_data": structured_data,
        "memory_context": memory_context,
        "all_candidates": merged,
    }


def render_context(fused: dict[str, Any]) -> str:
    """Render the dict returned by :func:`fuse_context` as the prompt context text."""
    parts: list[str] = []

    clinical_context = fused.get("clinical_context", [])
    if clinical_context:
        parts.append("=== Ngữ cảnh y khoa ===")
        parts.extend(str(passage) for passage in clinical_context)

    structured_data = fused.get("structured_data", [])
    if structured_data:
        parts.append("\n=== Dữ liệu cấu trúc ===")
        parts.extend(str(item) for item in structured_data)

    memory_context = fused.get("memory_context", [])
    if memory_context:
        parts.append("\n=== Ghi chú đặc biệt ===")
        parts.extend(str(mem) for mem in memory_context)

    return "\n".join(parts).strip() or "Không có dữ liệu ngữ cảnh."
