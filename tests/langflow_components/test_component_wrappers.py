"""Langflow components must stay thin wrappers over the shared ``src`` code."""
from __future__ import annotations

import logging
from unittest.mock import MagicMock, patch

from lfx.schema import Data, Message


class FakeQdrant:
    instances: list["FakeQdrant"] = []

    def __init__(self, url, collection, exists=False):
        self.url, self.collection, self.exists = url, collection, exists
        self.ensured_with = None
        self.upserts: list[tuple[list, list]] = []
        FakeQdrant.instances.append(self)

    def health(self):
        return self.exists

    def ensure_collection(self, size):
        self.ensured_with = size

    def upsert_chunks(self, chunks, vectors):
        self.upserts.append((list(chunks), list(vectors)))
        return len(chunks)


def _ingest_component(chunks, batch=2):
    from ingestion_components.qdrant_ingest import QdrantIngestComponent

    comp = QdrantIngestComponent.__new__(QdrantIngestComponent)
    comp.chunks = chunks
    comp.embedding = MagicMock()
    comp.embedding.embed_query.return_value = [0.0] * 8
    comp.embedding.embed_documents.side_effect = lambda texts: [[1.0] * 8 for _ in texts]
    comp.collection_name = "clinical_chunks"
    comp.host, comp.port, comp.batch_size = "qdrant", "6333", batch
    return comp


def _rec(i, text="x"):
    return Data(data={"text": text, "chunk_ref_code": f"C{i}", "patient_ref_code": "P1",
                      "examination_ref_code": "", "date": "", "tenant_id": "t"})


def test_qdrant_ingest_uses_shared_client_and_batches():
    FakeQdrant.instances.clear()
    comp = _ingest_component([_rec(1), _rec(2), _rec(3), _rec(4, text="  ")])

    with patch("ingestion_components.qdrant_ingest.ClinicalQdrant", FakeQdrant):
        count = comp.ingest()

    qdrant = FakeQdrant.instances[0]
    assert count == 3                              # blank-text chunk skipped
    assert qdrant.url == "http://qdrant:6333"
    assert qdrant.ensured_with == 8                # created with probed dimension
    assert [len(c) for c, _ in qdrant.upserts] == [2, 1]
    first = qdrant.upserts[0][0][0]
    assert first.examination_ref_code is None and first.date is None


def test_qdrant_ingest_does_not_probe_when_collection_exists():
    FakeQdrant.instances.clear()
    comp = _ingest_component([_rec(1)])

    with patch("ingestion_components.qdrant_ingest.ClinicalQdrant",
               lambda url, coll: FakeQdrant(url, coll, exists=True)):
        comp.ingest()

    assert FakeQdrant.instances[0].ensured_with is None
    comp.embedding.embed_query.assert_not_called()


def test_qdrant_ingest_without_chunks_is_a_noop():
    comp = _ingest_component(None)
    assert comp.ingest() == 0


def test_memory_extraction_returns_stored_facts():
    """Regression: the component used ``f.__dict__`` on dicts and crashed."""
    from memory.memory_extraction import MemoryExtractionToolComponent

    stored = [{"memory_key": "allergy", "memory_value": "penicillin", "memory_type": "clinical"}]
    manager = MagicMock()
    manager.extract_and_store.return_value = stored

    comp = MemoryExtractionToolComponent.__new__(MemoryExtractionToolComponent)
    comp.patient_ref_code = "P1"
    comp.query = Message(text="tôi dị ứng penicillin")
    comp.answer = Message(text="đã ghi nhận")
    comp.llm = MagicMock()

    with patch("memory.memory_extraction.get_settings", return_value=MagicMock(postgres_dsn="x")), \
         patch("memory.memory_extraction.MemoryManager", return_value=manager):
        result = comp.run()

    assert result.data == {"status": "success", "facts": stored}


def test_context_fusion_does_not_log_clinical_text(caplog):
    from query_components.context_fusion import ContextFusionComponent

    comp = ContextFusionComponent.__new__(ContextFusionComponent)
    comp.ranked_candidates = [{"text": "BN Nguyen Van A bi viem gan B", "chunk_ref_code": "V1"}]
    comp.sql_candidates = comp.graph_evidence = comp.memory_entries = None

    with caplog.at_level(logging.DEBUG):
        result = comp.fuse()

    assert "viem gan B" in result.text
    assert "viem gan B" not in caplog.text
