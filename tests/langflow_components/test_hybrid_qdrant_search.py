"""Tests for HybridQdrantSearch component."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

from lfx.schema import Data, Message, DataFrame


def _make_fake_point(point_id, score, text, chunk_ref_code="CHK001", patient_ref_code="DR180001474"):
    """Create a mock Qdrant ScoredPoint / QueryPoint."""
    pt = MagicMock()
    pt.id = point_id
    pt.score = score
    pt.payload = {
        "text": text,
        "chunk_ref_code": chunk_ref_code,
        "patient_ref_code": patient_ref_code,
        "examination_ref_code": "EXAM001",
        "chunk_type": "lab",
        "source_ref_type": "lab_panel",
        "source_ref_code": "LP001",
        "date": "2026-03-20",
    }
    return pt


@patch("qdrant_client.QdrantClient")
def test_dense_only_search_returns_list_data(mock_qc):
    """search() in dense-only mode returns list[Data] sorted by score desc."""
    from query_components.hybrid_qdrant_search import HybridQdrantSearch

    # Reset the class-level QdrantClient singleton so the mock takes effect
    HybridQdrantSearch._qclient = None

    comp = HybridQdrantSearch.__new__(HybridQdrantSearch)
    comp.search_query = Message(text="huyết áp")
    comp.analysis = None
    comp.number_of_results = 3
    comp.hybrid_search = False
    comp.collection_name = "clinical_chunks"
    comp.host = "qdrant"
    comp.port = "6333"
    comp.vector_name = ""

    mock_embedding = MagicMock()
    mock_embedding.embed_query.return_value = [0.05] * 1024
    comp.embedding = mock_embedding

    fake_points = [
        _make_fake_point(1, 0.70, "BP 135/63 bình thường", chunk_ref_code="CHK_VS001"),
        _make_fake_point(2, 0.88, "Huyết áp tâm thu 135", chunk_ref_code="CHK_VS002"),
    ]
    mock_client = MagicMock()
    mock_client.query_points.return_value.points = fake_points
    mock_qc.return_value = mock_client

    result = comp.search()
    records = result.to_dict(orient="records")

    assert isinstance(result, DataFrame)
    assert len(records) == 2
    assert records[0]["score"] >= records[1]["score"]
    assert records[0]["source"] == "vector (dense)"


@patch("qdrant_client.QdrantClient")
def test_search_with_analysis_filter(mock_qc):
    """search() applies patient_scope filter from analysis data."""
    from query_components.hybrid_qdrant_search import HybridQdrantSearch

    # Reset the class-level QdrantClient singleton so the mock takes effect
    HybridQdrantSearch._qclient = None

    comp = HybridQdrantSearch.__new__(HybridQdrantSearch)
    comp.search_query = Message(text="men gan")
    comp.analysis = Data(data={
        "patient_scope": "DR180001474",
        "retrieval_plan": {"vector": {"chunk_type": "lab"}},
    })
    comp.number_of_results = 5
    comp.hybrid_search = False
    comp.collection_name = "clinical_chunks"
    comp.host = "qdrant"
    comp.port = "6333"
    comp.vector_name = ""

    mock_embedding = MagicMock()
    mock_embedding.embed_query.return_value = [0.2] * 1024
    comp.embedding = mock_embedding

    mock_client = MagicMock()
    mock_client.query_points.return_value.points = [_make_fake_point(1, 0.91, "GOT/ALT result")]
    mock_qc.return_value = mock_client

    result = comp.search()
    records = result.to_dict(orient="records")

    assert isinstance(result, DataFrame)
    assert len(records) == 1
    assert records[0]["text"] == "GOT/ALT result"