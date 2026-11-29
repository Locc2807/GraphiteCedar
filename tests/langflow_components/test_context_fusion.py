"""Tests for ContextFusionComponent."""
from __future__ import annotations

from lfx.schema import Data, DataFrame, Message


def test_fuse_combines_all_sources():
    """fuse() merges DataFrame inputs from Vector, SQL, Graph, and Memory and returns Message."""
    from query_components.context_fusion import ContextFusionComponent

    comp = ContextFusionComponent.__new__(ContextFusionComponent)

    # 1. Vector candidates (DataFrame)
    comp.ranked_candidates = DataFrame([
        {"chunk_ref_code": "VEC001", "text": "Vector result one", "score": 0.85, "source": "vector"},
        {"chunk_ref_code": "VEC002", "text": "Vector result two", "score": 0.75, "source": "vector"},
    ])

    # 2. SQL candidates (DataFrame) — VEC001 is duplicate, should be deduped
    comp.sql_candidates = DataFrame([
        {"chunk_ref_code": "VEC001", "text": "Vector result one", "score": 0.90, "source": "sql"},
        {"chunk_ref_code": "SQL001", "text": "SQL result unique", "score": 0.80, "source": "sql"},
    ])

    # 3. Graph evidence (DataFrame)
    comp.graph_evidence = DataFrame([
        {"source": "patient_graph", "examination_ref_code": "EXAM123", "text": "Graph timeline data"},
    ])

    # 4. Memory entries (DataFrame)
    comp.memory_entries = DataFrame([
        {"memory_key": "allergy", "memory_value": "Penicillin", "memory_type": "profile", "confidence": 1.0, "is_active": True},
        {"memory_key": "preference", "memory_value": "Prefers morning visits", "memory_type": "clinical", "confidence": 0.8, "is_active": True},
    ])

    result = comp.fuse()

    # Output is a Message
    assert isinstance(result, Message)

    # Check that text contains aggregated context
    assert "Vector result one" in result.text
    assert "Vector result two" in result.text
    assert "SQL result unique" in result.text
    assert "Graph timeline data" in result.text
    assert "allergy: Penicillin" in result.text
    assert "Prefers morning visits" in result.text


def test_fuse_with_data_wrapper():
    """fuse() handles runtime shape: single Data object wrapping results (lfx runtime path).

    At runtime Langflow converts a DataFrame output to a single
    ``Data(data={"results": [...]})`` when connecting to a ``Data``-accepting
    input.  ``_extract_records`` must find the list regardless of wrapper key.
    """
    from query_components.context_fusion import ContextFusionComponent

    comp = ContextFusionComponent.__new__(ContextFusionComponent)
    # Simulate the lfx runtime shape — a single Data with "results" key
    comp.ranked_candidates = Data(data={
        "results": [
            {"chunk_ref_code": "VEC001", "text": "Wrapped vector result", "score": 0.85, "source": "vector"},
        ]
    })
    comp.sql_candidates = Data(data={"results": []})
    comp.graph_evidence = Data(data={"results": []})
    comp.memory_entries = Data(data={"results": []})

    result = comp.fuse()

    assert isinstance(result, Message)
    assert "Wrapped vector result" in result.text


def test_fuse_empty_inputs():
    """fuse() with all empty inputs returns Message with fallback text."""
    from query_components.context_fusion import ContextFusionComponent

    comp = ContextFusionComponent.__new__(ContextFusionComponent)
    comp.ranked_candidates = DataFrame([])
    comp.sql_candidates = DataFrame([])
    comp.graph_evidence = DataFrame([])
    comp.memory_entries = DataFrame([])

    result = comp.fuse()

    assert isinstance(result, Message)
    assert "Không có dữ liệu ngữ cảnh" in result.text