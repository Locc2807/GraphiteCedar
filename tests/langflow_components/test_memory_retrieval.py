"""Tests for MemoryRetrievalComponent."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

from lfx.schema import Data, DataFrame


def _make_analysis_data(**overrides):
    """Build a Data payload matching QueryAnalyzerComponent output shape."""
    payload = {
        "user_intent": "Xét nghiệm gan",
        "patient_scope": "DR180001474",
        "rewritten_query": "",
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


def test_retrieve_returns_memory_entries():
    """retrieve() returns DataFrame of memory entries for patient_scope."""
    from memory.memory_retrieval import MemoryRetrievalComponent

    comp = MemoryRetrievalComponent.__new__(MemoryRetrievalComponent)
    comp.analysis = _make_analysis_data()

    mock_entries = [
        {"memory_key": "allergy", "memory_value": "Penicillin", "memory_type": "profile", "confidence": 1.0, "is_active": True},
        {"memory_key": "preference", "memory_value": "Prefers morning visits", "memory_type": "clinical", "confidence": 0.8, "is_active": True},
    ]

    with patch("memory.memory_retrieval.MemoryManager") as mock_manager_class:
        mock_manager = MagicMock()
        mock_manager.get_memory.return_value = mock_entries
        mock_manager_class.return_value = mock_manager

        with patch("memory.memory_retrieval.get_settings") as mock_settings:
            mock_settings.return_value = MagicMock(postgres_dsn="postgresql://app:app@postgres:5432/graph_rag")
            result = comp.retrieve()

    assert isinstance(result, DataFrame)
    records = result.to_dict(orient="records")
    assert len(records) == 2
    assert records[0]["memory_key"] == "allergy"
    assert records[0]["memory_value"] == "Penicillin"
    assert records[1]["memory_key"] == "preference"


def test_retrieve_empty_analysis():
    """retrieve() with empty analysis returns empty DataFrame."""
    from memory.memory_retrieval import MemoryRetrievalComponent

    comp = MemoryRetrievalComponent.__new__(MemoryRetrievalComponent)
    comp.analysis = None

    result = comp.retrieve()

    assert isinstance(result, DataFrame)
    assert result.to_dict(orient="records") == []


def test_retrieve_no_patient_scope_returns_empty():
    """retrieve() with analysis but no patient_scope returns empty DataFrame."""
    from memory.memory_retrieval import MemoryRetrievalComponent

    comp = MemoryRetrievalComponent.__new__(MemoryRetrievalComponent)
    comp.analysis = _make_analysis_data(patient_scope=None)

    result = comp.retrieve()

    assert isinstance(result, DataFrame)
    assert result.to_dict(orient="records") == []


def test_retrieve_dict_input():
    """retrieve() accepts plain dict as analysis input."""
    from memory.memory_retrieval import MemoryRetrievalComponent

    comp = MemoryRetrievalComponent.__new__(MemoryRetrievalComponent)
    comp.analysis = _make_analysis_data()  # pass Data object, not raw dict

    with patch("memory.memory_retrieval.MemoryManager") as mock_manager_class:
        mock_manager = MagicMock()
        mock_manager.get_memory.return_value = []
        mock_manager_class.return_value = mock_manager

        with patch("memory.memory_retrieval.get_settings") as mock_settings:
            mock_settings.return_value = MagicMock(postgres_dsn="postgresql://app:app@postgres:5432/graph_rag")
            result = comp.retrieve()

    assert isinstance(result, DataFrame)
    assert len(result.to_dict(orient="records")) == 0
    mock_manager.get_memory.assert_called_once_with("DR180001474")