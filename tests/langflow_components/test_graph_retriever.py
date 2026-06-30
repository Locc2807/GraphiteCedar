"""Tests for GraphRetrieverComponent."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

from lfx.schema import Data


def _make_analysis_data(**overrides):
    """Build a Data payload matching ClinicalQueryAnalyzer output shape."""
    payload = {
        "user_intent": "Xét nghiệm gan",
        "patient_scope": "DR180001474",
        "need_rewrite": False,
        "rewritten_query": "",
        "need_hyde": False,
        "hyde_document": "",
        "retrieval_plan": {"sql": True, "vector": True, "graph": True},
        "intent_classification": "lab_review",
        "confidence": 0.9,
        "sql_query": "",
        "vector_query": "",
        "graph_params": {"limit": 10},
    }
    payload.update(overrides)
    return Data(data=payload)


def test_retrieve_returns_evidence():
    """retrieve() returns Data with evidence list and source=patient_graph."""
    from query_components.graph_retriever import GraphRetrieverComponent

    comp = GraphRetrieverComponent.__new__(GraphRetrieverComponent)
    comp.analysis = _make_analysis_data()
    comp.patient_ref_code = "DR180001474"

    mock_evidence = MagicMock()
    mock_evidence.__dict__ = {
        "source": "patient_graph",
        "examination_ref_code": "EXAM001",
        "text": "Bệnh nhân có tiền sử gan nhiễm mỡ",
        "data": {"limit": 10},
    }
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = [mock_evidence]

    with patch("query_components.graph_retriever._GraphRetriever", return_value=mock_retriever), \
         patch("query_components.graph_retriever.Neo4jClient") as mock_client, \
         patch("query_components.graph_retriever.get_settings") as mock_settings:
        mock_settings.return_value = MagicMock(
            neo4j_uri="bolt://localhost:7687",
            neo4j_user="neo4j",
            neo4j_password="password"
        )
        result = comp.retrieve()

    assert isinstance(result, Data)
    data = result.data
    assert data["source"] == "patient_graph"
    assert data["evidence_count"] == 1
    assert isinstance(data["evidence"], list)
    assert data["evidence"][0]["examination_ref_code"] == "EXAM001"
    assert data["evidence"][0]["text"] == "Bệnh nhân có tiền sử gan nhiễm mỡ"
    assert data["query_intent"] == "lab_review"


def test_retrieve_empty_analysis():
    """retrieve() with empty analysis returns empty evidence Data."""
    from query_components.graph_retriever import GraphRetrieverComponent

    comp = GraphRetrieverComponent.__new__(GraphRetrieverComponent)
    comp.analysis = None
    comp.patient_ref_code = ""

    result = comp.retrieve()

    assert isinstance(result, Data)
    assert result.data["source"] == "patient_graph"
    assert result.data["evidence"] == []
    assert "error" in result.data
