"""Tests for SQLRetrieverComponent."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

from lfx.schema import Data, DataFrame


def _make_analysis_data(**overrides):
    """Build a Data payload matching QueryAnalyzerComponent output shape."""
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
    """retrieve() returns DataFrame of candidates and source=sql."""
    from query_components.sql_retriever import SQLRetrieverComponent

    comp = SQLRetrieverComponent.__new__(SQLRetrieverComponent)
    comp.analysis = _make_analysis_data()
    comp.patient_ref_code = "DR180001474"

    mock_candidate = {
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

    assert isinstance(result, DataFrame)
    records = result.to_dict(orient="records")
    assert len(records) == 1
    assert records[0]["source"] == "sql"
    assert records[0]["chunk_ref_code"] == "CHUNK001"
    assert records[0]["text"] == "ALT 23.34 U/l"
    assert records[0]["score"] == 0.95


def test_retrieve_empty_analysis():
    """retrieve() with empty analysis returns empty DataFrame."""
    from query_components.sql_retriever import SQLRetrieverComponent

    comp = SQLRetrieverComponent.__new__(SQLRetrieverComponent)
    comp.analysis = None
    comp.patient_ref_code = ""

    result = comp.retrieve()

    assert isinstance(result, DataFrame)
    assert result.to_dict(orient="records") == []


def test_retrieve_dict_input():
    """retrieve() accepts plain dict as analysis input and falls back to patient_scope."""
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

    assert isinstance(result, DataFrame)
    assert len(result.to_dict(orient="records")) == 0
    mock_retriever.retrieve.assert_called_once()
    args, _ = mock_retriever.retrieve.call_args
    assert args[1] == "DR180001474"
