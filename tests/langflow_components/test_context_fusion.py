"""Tests for ContextFusionComponent."""
from __future__ import annotations

from lfx.schema import Data


def test_fuse_combines_all_sources():
    """fuse() successfully merges list[Data] vector candidates, SQL, Graph, and Memory inputs."""
    from query_components.context_fusion import ContextFusionComponent

    comp = ContextFusionComponent.__new__(ContextFusionComponent)

    # 1. Vector candidates (list[Data])
    vector_data_list = [
        Data(data={"chunk_ref_code": "VEC001", "text": "Vector result one", "score": 0.85, "source": "vector"}),
        Data(data={"chunk_ref_code": "VEC002", "text": "Vector result two", "score": 0.75, "source": "vector"}),
    ]
    comp.ranked_candidates = vector_data_list

    # 2. SQL candidates (Data)
    sql_data = Data(data={
        "candidates": [
            {"chunk_ref_code": "VEC001", "text": "Vector result one", "score": 0.90, "source": "sql"},  # duplicate ref, should be skipped
            {"chunk_ref_code": "SQL001", "text": "SQL result unique", "score": 0.80, "source": "sql"},
        ]
    })
    comp.sql_candidates = sql_data

    # 3. Graph evidence (Data)
    graph_data = Data(data={
        "evidence": [
            {"source": "patient_graph", "examination_ref_code": "EXAM123", "text": "Graph timeline data", "data": {}},
        ]
    })
    comp.graph_evidence = graph_data

    # 4. Memory entries (Data)
    memory_data = Data(data={
        "memory": [
            {"memory_key": "allergy", "memory_value": "Penicillin", "memory_type": "profile", "confidence": 1.0, "is_active": True},
            {"memory_key": "preference", "memory_value": "Prefers morning visits", "memory_type": "clinical", "confidence": 0.8, "is_active": False},
        ]
    })
    comp.memory_entries = memory_data

    result = comp.fuse()

    assert isinstance(result, Data)
    res_data = result.data

    # Check metrics
    assert res_data["input_vector"] == 2
    assert res_data["input_sql"] == 2  # raw input count (2 SQL candidates fed); dedup handled inside fuse_context
    assert res_data["input_graph"] == 1
    assert res_data["input_memory"] == 2

    # Check contents
    assert len(res_data["clinical_context"]) > 0
    assert "Vector result one" in res_data["clinical_context"]
    assert "SQL result unique" in res_data["clinical_context"]
    assert "Graph timeline data" in res_data["clinical_context"]

    # Memory context
    assert len(res_data["memory_context"]) == 1
    assert "allergy: Penicillin" in res_data["memory_context"]

    # Structured data check
    # Check that SQL candidate is in structured_data
    struct_sources = [item["source"] for item in res_data["structured_data"]]
    assert "sql" in struct_sources
    assert "patient_graph" in struct_sources
