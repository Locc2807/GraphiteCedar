"""Optional, lazily loaded BGE-M3 sparse encoder and the hybrid-search fallback."""
from __future__ import annotations

import os
import sys
import threading
import time
import types
from unittest.mock import MagicMock, patch

from config.config import Settings
from lfx.schema import Data, Message
from retrieval import sparse_encoder
from retrieval.sparse_encoder import SparseEncoder, SparseEncoderUnavailable


class FakeModel:
    constructed: list[dict] = []

    def __init__(self, name, use_fp16=False, **kwargs):
        time.sleep(0.05)  # widen the race window for the concurrency test
        FakeModel.constructed.append({"name": name, "use_fp16": use_fp16, **kwargs})

    def encode(self, texts, **kwargs):
        self.last = kwargs
        return {"lexical_weights": [{"101": 0.5, "7": 0.25} for _ in texts]}


class OldApiModel(FakeModel):
    """FlagEmbedding < 1.3: no ``devices`` keyword."""

    def __init__(self, name, use_fp16=False, device=None):
        super().__init__(name, use_fp16=use_fp16, device=device)


def _flag_embedding(model_cls):
    FakeModel.constructed.clear()
    return patch.dict(sys.modules, {"FlagEmbedding": types.SimpleNamespace(BGEM3FlagModel=model_cls)})


def _clean_env(**extra):
    return patch.dict(os.environ, extra, clear=True)


# --------------------------------------------------------------------------- #

def test_defaults_are_cpu_without_fp16():
    with _clean_env():
        enc = SparseEncoder()

    assert (enc.model_name, enc.device, enc.use_fp16, enc.max_length) == ("BAAI/bge-m3", "cpu", False, 512)


def test_fp16_is_only_honoured_on_cuda():
    with _clean_env(EMBEDDING_USE_FP16="true", EMBEDDING_DEVICE="cuda:0", EMBEDDING_MAX_LENGTH="256"):
        gpu = SparseEncoder()
    with _clean_env(EMBEDDING_USE_FP16="true", EMBEDDING_DEVICE="cpu"):
        cpu = SparseEncoder()

    assert gpu.use_fp16 is True and gpu.max_length == 256
    assert cpu.use_fp16 is False


def test_model_loads_once_even_with_concurrent_first_requests():
    with _flag_embedding(FakeModel), _clean_env():
        enc = SparseEncoder()
        threads = [threading.Thread(target=enc.encode_one, args=("q",)) for _ in range(8)]
        [t.start() for t in threads]
        [t.join() for t in threads]

    assert len(FakeModel.constructed) == 1
    assert FakeModel.constructed[0]["devices"] == "cpu"


def test_falls_back_to_the_old_device_keyword():
    with _flag_embedding(OldApiModel), _clean_env(EMBEDDING_DEVICE="cuda:1"):
        SparseEncoder().load()

    assert FakeModel.constructed[0]["device"] == "cuda:1"


def test_encode_returns_int_keyed_weights_and_passes_max_length():
    with _flag_embedding(FakeModel), _clean_env(EMBEDDING_MAX_LENGTH="128"):
        enc = SparseEncoder()
        out = enc.encode(["a", "b"], batch_size=4)

    assert out == [{101: 0.5, 7: 0.25}, {101: 0.5, 7: 0.25}]
    assert enc._model.last == {"batch_size": 4, "max_length": 128, "return_dense": False, "return_sparse": True}
    assert enc.encode([]) == []


def test_missing_flagembedding_is_reported_once_and_remembered():
    attempts = []

    class Boom(dict):
        def __getattr__(self, name):
            attempts.append(name)
            raise ImportError("No module named 'torch'")

    with patch.dict(sys.modules, {"FlagEmbedding": Boom()}), _clean_env():
        enc = SparseEncoder()
        after_first = None
        for _ in range(3):
            try:
                enc.encode_one("q")
                raise AssertionError("expected SparseEncoderUnavailable")
            except SparseEncoderUnavailable as exc:
                assert "No module named 'torch'" in str(exc)
            if after_first is None:
                after_first = len(attempts)

    # One import attempt happens on the first query. How many attributes it probes depends on
    # the Python version (3.12 also touches __spec__/__path__), so assert that later queries
    # add no further probes rather than a fixed count.
    assert after_first > 0
    assert len(attempts) == after_first  # the failed import is not retried per query


def test_shared_encoder_is_a_singleton_until_reset():
    sparse_encoder.reset_sparse_encoder()
    a = sparse_encoder.get_sparse_encoder()
    assert sparse_encoder.get_sparse_encoder() is a
    sparse_encoder.reset_sparse_encoder()
    assert sparse_encoder.get_sparse_encoder() is not a
    sparse_encoder.reset_sparse_encoder()


def test_hybrid_search_is_off_by_default():
    with _clean_env():
        from config.config import get_settings

        assert get_settings().hybrid_search_enabled is False
    assert Settings().hybrid_search_enabled is False


# --------------------------------------------------------------------------- #
#  HybridQdrantSearch degrades to dense-only
# --------------------------------------------------------------------------- #

def _component(hybrid=True):
    from query_components.hybrid_qdrant_search import HybridQdrantSearch

    HybridQdrantSearch._qclient = None
    HybridQdrantSearch._sparse_unavailable_logged = False
    comp = HybridQdrantSearch.__new__(HybridQdrantSearch)
    comp.search_query = Message(text="men gan")
    comp.analysis = Data(data={"patient_scope": "PAT-TEST-001"})  # search is fail-closed without a scope
    comp.number_of_results = 3
    comp.hybrid_search = hybrid
    comp.collection_name = "clinical_chunks"
    comp.host, comp.port, comp.vector_name = "qdrant", "6333", ""
    comp.embedding = MagicMock()
    comp.embedding.embed_query.return_value = [0.1] * 4
    return comp


def _point():
    pt = MagicMock()
    pt.score = 0.9
    pt.payload = {"text": "ALT 40", "chunk_ref_code": "C1"}
    return pt


def _run(comp, *, enabled=True, encoder_error=None, weights=None):
    client = MagicMock()
    client.query_points.return_value.points = [_point()]
    encoder = MagicMock(side_effect=encoder_error) if encoder_error else MagicMock(return_value=weights or {})
    with patch("qdrant_client.QdrantClient", return_value=client), \
         patch("query_components.hybrid_qdrant_search.get_settings",
               return_value=MagicMock(hybrid_search_enabled=enabled)), \
         patch.object(type(comp), "_get_bge_m3_model", encoder):
        records = comp.search().to_dict(orient="records")
    return records, client, encoder


def test_hybrid_falls_back_to_dense_when_encoder_unavailable():
    comp = _component()

    records, client, _ = _run(comp, encoder_error=SparseEncoderUnavailable("no torch"))

    assert records[0]["source"] == "vector (dense)"
    assert "prefetch" not in client.query_points.call_args.kwargs


def test_hybrid_unavailable_warning_is_logged_only_once():
    comp = _component()
    with patch("query_components.hybrid_qdrant_search.logger") as log:
        _run(comp, encoder_error=SparseEncoderUnavailable("no torch"))
        _run(comp, encoder_error=SparseEncoderUnavailable("no torch"))

    assert log.warning.call_count == 1


def test_kill_switch_skips_the_encoder_entirely():
    comp = _component(hybrid=True)

    records, _, encoder = _run(comp, enabled=False)

    assert records[0]["source"] == "vector (dense)"
    encoder.assert_not_called()


def test_hybrid_uses_sparse_prefetch_when_available():
    comp = _component()

    records, client, _ = _run(comp, weights={101: 0.5, 7: 0.25})

    assert records[0]["source"] == "vector (hybrid)"
    assert len(client.query_points.call_args.kwargs["prefetch"]) == 2
