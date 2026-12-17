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
    comp.analysis = Data(data={"patient_scope": "PAT-TEST-001"})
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
        _make_fake_point(1, 0.70, "BP 120/80 bình thường", chunk_ref_code="CHK_VS001"),
        _make_fake_point(2, 0.88, "Huyết áp tâm thu 120", chunk_ref_code="CHK_VS002"),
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


def _unscoped_component(analysis):
    from query_components.hybrid_qdrant_search import HybridQdrantSearch

    HybridQdrantSearch._qclient = None
    comp = HybridQdrantSearch.__new__(HybridQdrantSearch)
    comp.search_query = Message(text="men gan")
    comp.analysis = analysis
    comp.number_of_results = 5
    comp.hybrid_search = False
    comp.collection_name = "clinical_chunks"
    comp.host = "qdrant"
    comp.port = "6333"
    comp.vector_name = ""
    comp.embedding = MagicMock()
    return comp


@patch("qdrant_client.QdrantClient")
def test_search_without_patient_scope_fails_closed(mock_qc):
    """No patient scope must never become an unfiltered, cross-patient search."""
    cases = [
        None,
        Data(data={}),
        Data(data={"patient_scope": ""}),
        Data(data={"patient_scope": None}),
        Data(data={"vector_filter": {"chunk_type": "lab_item"}}),  # hints alone are not a scope
        {"retrieval_plan": {"vector": True}},
    ]
    for analysis in cases:
        comp = _unscoped_component(analysis)
        result = comp.search()

        assert isinstance(result, DataFrame)
        assert len(result) == 0, analysis
        comp.embedding.embed_query.assert_not_called()
        mock_qc.return_value.query_points.assert_not_called()
        mock_qc.return_value.search.assert_not_called()


@patch("qdrant_client.QdrantClient")
def test_search_always_filters_on_patient_scope(mock_qc):
    """The patient filter is present in the Qdrant query when a scope is given."""
    comp = _unscoped_component(Data(data={"patient_scope": "PAT-TEST-001"}))
    comp.embedding.embed_query.return_value = [0.2] * 1024
    mock_client = MagicMock()
    mock_client.query_points.return_value.points = [_make_fake_point(1, 0.9, "x")]
    mock_qc.return_value = mock_client

    comp.search()

    flt = mock_client.query_points.call_args.kwargs["query_filter"]
    assert [(c.key, c.match.value) for c in flt.must] == [("patient_ref_code", "PAT-TEST-001")]

