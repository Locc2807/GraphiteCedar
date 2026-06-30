"""Tests for SQLRetrieverComponent."""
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
        "retrieval_plan": {"sql": True, "vector": True, "graph": False},
        "intent_classification": "lab_review",
        "confidence": 0.9,
        "sql_query": "SELECT * FROM lab_items WHERE canonical_name = 'ALT'",
        "vector_query": "xét nghiệm gan",
        "graph_params": {},
    }
    payload.update(overrides)
    return Data(data=payload)


def test_retrieve_returns_candidates():
    """retrieve() returns Data with candidates list and source=sql."""
    from query_components.sql_retriever import SQLRetrieverComponent

    comp = SQLRetrieverComponent.__new__(SQLRetrieverComponent)
    comp.analysis = _make_analysis_data()
    comp.patient_ref_code = "DR180001474"

    mock_candidate = MagicMock()
    mock_candidate.__dict__ = {
        "chunk_ref_code": "CHUNK001",
        "text": "ALT 23.34 U/l",
        "score": 0.95,
        "source": "sql",
        "metadata": {},
    }
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = [mock_candidate]

    with patch("query_components.sql_retriever._SQLRetriever", return_value=mock_retriever), \
         patch("query_components.sql_retriever.get_settings") as mock_settings:
        mock_settings.return_value = MagicMock(postgres_dsn="postgresql://app:app@postgres:5432/graph_rag")
        result = comp.retrieve()

    assert isinstance(result, Data)
    data = result.data
    assert data["source"] == "sql"
    assert data["candidate_count"] == 1
    assert isinstance(data["candidates"], list)
    assert data["candidates"][0]["chunk_ref_code"] == "CHUNK001"
    assert data["candidates"][0]["text"] == "ALT 23.34 U/l"
    assert data["query_intent"] == "lab_review"


def test_retrieve_empty_analysis():
    """retrieve() with empty analysis returns error Data."""
    from query_components.sql_retriever import SQLRetrieverComponent

    comp = SQLRetrieverComponent.__new__(SQLRetrieverComponent)
    comp.analysis = None
    comp.patient_ref_code = ""

    result = comp.retrieve()

    assert isinstance(result, Data)
    assert result.data["source"] == "sql"
    assert result.data["candidates"] == []
    assert "error" in result.data


def test_retrieve_dict_input():
    """retrieve() accepts plain dict as analysis input."""
    from query_components.sql_retriever import SQLRetrieverComponent

    comp = SQLRetrieverComponent.__new__(SQLRetrieverComponent)
    comp.analysis = _make_analysis_data().data  # pass raw dict, not Data
    comp.patient_ref_code = ""

    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = []

    with patch("query_components.sql_retriever._SQLRetriever", return_value=mock_retriever), \
         patch("query_components.sql_retriever.get_settings") as mock_settings:
        mock_settings.return_value = MagicMock(postgres_dsn="postgresql://app:app@postgres:5432/graph_rag")
        result = comp.retrieve()

    assert isinstance(result, Data)
    assert result.data["candidate_count"] == 0
