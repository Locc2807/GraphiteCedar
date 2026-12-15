"""Secondary-step failures must surface as ``partial`` and be reconcilable."""
from __future__ import annotations

import json

import pytest

from ingestion.service import IngestionService

EXAM = {
    "patient_ref_code": "P1",
    "examination_ref_code": "E1",
    "date_of_examination": "2024-01-15",
    "diagnose": "Viêm gan B",
}
FILE = json.dumps(EXAM, ensure_ascii=False).encode("utf-8")


class FakePostgres:
    def __init__(self):
        self.runs: dict[str, dict] = {}
        self.artifacts: dict[str, dict] = {}
        self.bundle_upserts = 0
        self.fail_entities = False

    def save_raw_file(self, file_ref_code, filename, tenant_id, patient, sha, raw):
        self.artifacts[file_ref_code] = {
            "file_ref_code": file_ref_code,
            "filename": filename,
            "patient_ref_code": patient,
            "raw_json": raw,
        }

    def create_ingestion_run(self, ref, file_ref, status="processing"):
        self.runs[ref] = {
            "ingestion_run_ref_code": ref,
            "file_ref_code": file_ref,
            "status": status,
        }

    def update_ingestion_run(self, ref, status, error_message=None, counters=None):
        self.runs[ref].update(
            status=status, error_message=error_message, counters=counters or {}
        )

    def get_ingestion_run(self, ref):
        return self.runs.get(ref)

    def get_raw_artifact(self, file_ref):
        return self.artifacts.get(file_ref)

    def list_ingestion_runs(self, statuses=None, limit=50):
        return [
            r for r in self.runs.values() if not statuses or r["status"] in statuses
        ][:limit]

    def upsert_normalized_bundle(self, bundle, file_ref):
        self.bundle_upserts += 1

    def upsert_entity_mentions(self, mentions):
        if self.fail_entities:
            raise RuntimeError("entities down")


class FakeNeo4j:
    def __init__(self, fail=False):
        self.fail = fail
        self.calls = 0

    def upsert_patient_graph(self, nodes, relationships):
        self.calls += 1
        if self.fail:
            raise RuntimeError("neo4j down")


class FakeEmbedder:
    def embed_texts(self, texts):
        return [[0.0, 0.0, 0.0] for _ in texts]


class FakeQdrant:
    def __init__(self, fail=False):
        self.fail = fail
        self.upserted = 0

    def ensure_collection(self, dim):
        pass

    def upsert_chunks(self, chunks, embeddings):
        if self.fail:
            raise RuntimeError("qdrant down")
        self.upserted += len(chunks)


def _service(*, neo4j_fail=False, qdrant_fail=False):
    pg = FakePostgres()
    neo4j = FakeNeo4j(neo4j_fail)
    qdrant = FakeQdrant(qdrant_fail)
    return IngestionService(pg, FakeEmbedder(), qdrant, neo4j), pg, neo4j, qdrant


def test_all_steps_ok_is_succeeded():
    svc, pg, _, qdrant = _service()

    result = svc.ingest_file(FILE, "a.json")

    assert result["status"] == "succeeded"
    assert result["failed_steps"] == []
    assert qdrant.upserted > 0
    assert pg.runs[result["ingestion_run_ref_code"]]["status"] == "succeeded"


@pytest.mark.parametrize(
    "kwargs,step",
    [({"neo4j_fail": True}, "neo4j"), ({"qdrant_fail": True}, "qdrant")],
)
def test_secondary_failure_is_partial(kwargs, step):
    svc, pg, _, _ = _service(**kwargs)

    result = svc.ingest_file(FILE, "a.json")

    run = pg.runs[result["ingestion_run_ref_code"]]
    assert result["status"] == run["status"] == "partial"
    assert result["failed_steps"] == [step]
    assert step in run["error_message"]
    assert run["counters"]["warnings"]


def test_entity_failure_is_partial():
    svc, pg, _, _ = _service()
    pg.fail_entities = True

    result = svc.ingest_file(FILE, "a.json")

    assert result["status"] == "partial"
    assert result["failed_steps"] == ["entities"]


def test_reconcile_repairs_partial_run():
    svc, pg, neo4j, qdrant = _service(neo4j_fail=True, qdrant_fail=True)
    ref = svc.ingest_file(FILE, "a.json")["ingestion_run_ref_code"]
    neo4j.fail = False
    qdrant.fail = False

    result = svc.reconcile_run(ref)

    assert result["status"] == "succeeded"
    assert result["reconciled"] is True
    assert pg.runs[ref]["status"] == "succeeded"
    assert pg.runs[ref]["error_message"] is None
    assert qdrant.upserted > 0


def test_reconcile_still_failing_stays_partial():
    svc, pg, _, _ = _service(qdrant_fail=True)
    ref = svc.ingest_file(FILE, "a.json")["ingestion_run_ref_code"]

    result = svc.reconcile_run(ref)

    assert result["status"] == "partial"
    assert result["failed_steps"] == ["qdrant"]


def test_reconcile_succeeded_is_noop():
    svc, pg, neo4j, _ = _service()
    ref = svc.ingest_file(FILE, "a.json")["ingestion_run_ref_code"]
    calls, upserts = neo4j.calls, pg.bundle_upserts

    result = svc.reconcile_run(ref)

    assert result["reconciled"] is False
    assert (neo4j.calls, pg.bundle_upserts) == (calls, upserts)


def test_reconcile_rejects_processing_and_unknown():
    svc, pg, _, _ = _service()
    pg.create_ingestion_run("INGEST:x", "FILE:x", status="processing")

    with pytest.raises(ValueError):
        svc.reconcile_run("INGEST:x")
    with pytest.raises(LookupError):
        svc.reconcile_run("INGEST:missing")


def test_reconcile_failed_run_with_unparseable_artifact_stays_failed():
    svc, pg, _, _ = _service()
    result = svc.ingest_file(b"not json", "bad.json")
    assert result["status"] == "failed"
    ref = result["ingestion_run_ref_code"]

    again = svc.reconcile_run(ref)

    assert again["status"] == "failed"
    assert pg.runs[ref]["status"] == "failed"


def test_reconcile_pending_sweeps_partial_and_failed():
    svc, pg, neo4j, _ = _service(neo4j_fail=True)
    svc.ingest_file(FILE, "a.json")
    neo4j.fail = False

    results = svc.reconcile_pending()

    assert [r["status"] for r in results] == ["succeeded"]
