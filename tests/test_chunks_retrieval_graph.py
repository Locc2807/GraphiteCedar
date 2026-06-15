from __future__ import annotations

import json
import uuid
from unittest.mock import MagicMock, patch

import httpx
import pytest

from clinical_rag.chunks import build_chunks
from clinical_rag.clients import Neo4jClient, QdrantClient
from clinical_rag.neo4j_mapper import build_graph_projection
from clinical_rag.neo4j_mapper import GraphProjection
from clinical_rag.normalizer import normalize_bundle
from clinical_rag.parser import parse_clinical_json
from clinical_rag.postgres_repo import PostgresRepository
from clinical_rag.qdrant_payload import (
    ALLOWED_QDRANT_PAYLOAD_FIELDS,
    build_qdrant_payload,
)
from clinical_rag.retrieval import InMemoryChunkStore, fetch_chunks_for_candidates


class RecordingNeo4jSession:
    def __init__(self):
        self.calls = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def run(self, query, **params):
        self.calls.append((query, params))


class RecordingNeo4jDriver:
    def __init__(self):
        self.session_obj = RecordingNeo4jSession()

    def session(self):
        return self.session_obj


def _normalized_bundle(path):
    return normalize_bundle(parse_clinical_json(path.read_bytes(), path.name))


def _graph_refs(graph, rel_type):
    return {
        (rel["start_ref"], rel["end_ref"])
        for rel in graph.relationships
        if rel["type"] == rel_type
    }


def test_chunk_builder_creates_schema_aware_chunks_with_stable_refs(real_patient_file):
    bundle = normalize_bundle(
        parse_clinical_json(real_patient_file.read_bytes(), real_patient_file.name)
    )
    chunks = build_chunks(bundle)
    types = {chunk.chunk_type for chunk in chunks}

    assert {
        "encounter_overview",
        "clinical_note",
        "lab_panel",
        "lab_item_abnormal",
        "imaging_report",
        "prescription",
        "drug_item",
    }.issubset(types)
    sample = next(chunk for chunk in chunks if chunk.chunk_type == "lab_panel")
    assert sample.chunk_ref_code.startswith("CHK:")
    assert sample.patient_ref_code == "DR180001474"
    assert sample.source_ref_code == sample.source_ref_code.strip()
    assert sample.text_for_embedding
    assert sample.text_for_llm
    assert sample.content_sha256
    assert build_chunks(bundle)[0].chunk_ref_code == chunks[0].chunk_ref_code


def test_qdrant_payload_is_exactly_minimal_and_excludes_full_text(real_patient_file):
    bundle = normalize_bundle(
        parse_clinical_json(real_patient_file.read_bytes(), real_patient_file.name)
    )
    chunk = build_chunks(bundle)[0]

    payload = build_qdrant_payload(chunk)
    assert set(payload) == ALLOWED_QDRANT_PAYLOAD_FIELDS
    assert "text_for_llm" not in payload
    assert "text_for_embedding" not in payload
    assert "raw_json" not in payload
    assert payload["chunk_ref_code"] == chunk.chunk_ref_code


def test_retrieval_fetches_full_text_from_postgres_like_store_by_chunk_ref(
    real_patient_file,
):
    bundle = normalize_bundle(
        parse_clinical_json(real_patient_file.read_bytes(), real_patient_file.name)
    )
    chunks = build_chunks(bundle)
    store = InMemoryChunkStore(chunks)
    payload = build_qdrant_payload(chunks[0])

    fetched = fetch_chunks_for_candidates(
        [{"chunk_ref_code": payload["chunk_ref_code"], "score": 0.9}], store
    )
    assert fetched[0].chunk_ref_code == chunks[0].chunk_ref_code
    assert fetched[0].text_for_llm == chunks[0].text_for_llm
    assert fetched[0].score == 0.9


def test_neo4j_mapper_projects_relationships_without_losing_refs(real_patient_file):
    bundle = _normalized_bundle(real_patient_file)
    graph = build_graph_projection(bundle)

    labels = {node["label"] for node in graph.nodes}
    rel_types = {rel["type"] for rel in graph.relationships}
    assert {
        "Patient",
        "Encounter",
        "LabPanel",
        "LabObservation",
        "ImagingStudy",
        "Prescription",
        "MedicationOrder",
        "DrugConcept",
    }.issubset(labels)
    assert {
        "HAS_ENCOUNTER",
        "HAS_LAB_PANEL",
        "HAS_OBSERVATION",
        "HAS_IMAGING",
        "HAS_PRESCRIPTION",
        "CONTAINS",
        "OF_DRUG",
    }.issubset(rel_types)
    assert any(
        node["properties"].get("ref_code") == "DR180001474" for node in graph.nodes
    )
    assert any(
        node["properties"].get("ref_code") == "HSKBNT20260320083027343"
        for node in graph.nodes
    )


def test_neo4j_client_allows_only_whitelisted_labels_before_cypher_execution():
    graph = GraphProjection(
        nodes=[
            {
                "label": "Patient`) DETACH DELETE n //",
                "properties": {"ref_code": "DR180001474"},
            }
        ]
    )
    driver = RecordingNeo4jDriver()
    client = Neo4jClient("bolt://unused", "neo4j", "password")
    client.driver = driver

    with pytest.raises(ValueError, match="label"):
        client.upsert_graph(graph)

    assert driver.session_obj.calls == []


def test_neo4j_client_allows_only_whitelisted_relationship_types_before_cypher_execution():
    graph = GraphProjection(
        nodes=[
            {"label": "Patient", "properties": {"ref_code": "DR180001474"}},
            {"label": "Encounter", "properties": {"ref_code": "HSKBNT_SAFE"}},
        ],
        relationships=[
            {
                "start_ref": "DR180001474",
                "type": "HAS_ENCOUNTER]->() DETACH DELETE n //",
                "end_ref": "HSKBNT_SAFE",
            }
        ],
    )
    driver = RecordingNeo4jDriver()
    client = Neo4jClient("bolt://unused", "neo4j", "password")
    client.driver = driver

    with pytest.raises(ValueError, match="relationship"):
        client.upsert_graph(graph)

    assert driver.session_obj.calls == []


def test_neo4j_client_accepts_known_safe_graph_labels_and_relationship_types():
    graph = GraphProjection(
        nodes=[
            {"label": "Patient", "properties": {"ref_code": "DR180001474"}},
            {"label": "Encounter", "properties": {"ref_code": "HSKBNT_SAFE"}},
        ],
        relationships=[
            {
                "start_ref": "DR180001474",
                "type": "HAS_ENCOUNTER",
                "end_ref": "HSKBNT_SAFE",
            }
        ],
    )
    driver = RecordingNeo4jDriver()
    client = Neo4jClient("bolt://unused", "neo4j", "password")
    client.driver = driver

    client.upsert_graph(graph)

    queries = [query for query, _ in driver.session_obj.calls]
    assert any("MERGE (n:Patient" in query for query in queries)
    assert any("MERGE (a)-[r:HAS_ENCOUNTER]->(b)" in query for query in queries)


def test_neo4j_mapper_projects_diagnosis_mentions_and_condition_concepts_from_real_diagnosis_text(
    real_patient_file,
):
    bundle = _normalized_bundle(real_patient_file)
    assert any(
        (exam.raw_payload.get("diagnose") or "").strip() for exam in bundle.examinations
    )

    graph = build_graph_projection(bundle)
    labels = {node["label"] for node in graph.nodes}
    rel_types = {rel["type"] for rel in graph.relationships}

    assert {"DiagnosisMention", "ConditionConcept"}.issubset(labels)
    assert {"HAS_DIAGNOSIS", "OF_CONDITION"}.issubset(rel_types)
    assert any(
        "Viêm gan virus B" in str(node["properties"].values())
        for node in graph.nodes
        if node["label"] == "DiagnosisMention"
    )
    assert any(
        "viêm gan" in str(node["properties"].values()).lower()
        for node in graph.nodes
        if node["label"] == "ConditionConcept"
    )


def test_neo4j_mapper_projects_imaging_findings_and_body_structures_from_real_imaging_reports(
    real_patient_file,
):
    bundle = _normalized_bundle(real_patient_file)
    assert any(report.request and report.summary for report in bundle.image_reports)

    graph = build_graph_projection(bundle)
    labels = {node["label"] for node in graph.nodes}
    rel_types = {rel["type"] for rel in graph.relationships}

    assert {"ImagingFinding", "BodyStructure"}.issubset(labels)
    assert {"HAS_FINDING", "INVOLVES_BODY_STRUCTURE"}.issubset(rel_types)
    assert any(
        "viêm gan" in str(node["properties"].values()).lower()
        or "sỏi thận" in str(node["properties"].values()).lower()
        for node in graph.nodes
        if node["label"] == "ImagingFinding"
    )
    assert any(
        "gan" in str(node["properties"].values()).lower()
        or "thận" in str(node["properties"].values()).lower()
        for node in graph.nodes
        if node["label"] == "BodyStructure"
    )


def test_neo4j_mapper_links_same_patient_encounters_with_next_encounter_sorted_by_date(
    real_patient_file,
):
    bundle = _normalized_bundle(real_patient_file)
    dated_exams = sorted(
        [exam for exam in bundle.examinations if exam.date_of_examination],
        key=lambda exam: exam.date_of_examination,
    )
    assert len(dated_exams) > 1

    graph = build_graph_projection(bundle)
    expected_pairs = {
        (first.examination_ref_code, second.examination_ref_code)
        for first, second in zip(dated_exams, dated_exams[1:], strict=False)
    }

    assert expected_pairs.issubset(_graph_refs(graph, "NEXT_ENCOUNTER"))


def test_qdrant_point_id_is_deterministic_uuid5_not_chunk_ref(real_patient_file):
    """Qdrant point IDs must be UUID5 derived from chunk identity, not raw chunk_ref_code."""
    bundle = normalize_bundle(
        parse_clinical_json(real_patient_file.read_bytes(), real_patient_file.name)
    )
    chunks = build_chunks(bundle)[:1]
    chunk = chunks[0]

    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(
            (
                request.method,
                str(request.url),
                json.loads(request.content) if request.content else None,
            )
        )
        return httpx.Response(200, json={"result": {}})

    client = QdrantClient(
        "http://qdrant.test",
        "clinical_chunks",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    client.upsert_chunks(chunks, [[0.1, 0.2]])

    upsert = next(
        body
        for method, url, body in requests
        if method == "PUT"
        and url.endswith("/collections/clinical_chunks/points?wait=true")
    )
    point_id = upsert["points"][0]["id"]

    # Must NOT be the chunk_ref_code — currently fails because production uses chunk.chunk_ref_code as id
    assert point_id != chunk.chunk_ref_code, (
        f"Qdrant point id should be a deterministic UUID5 derived from chunk identity, "
        f"not the raw chunk_ref_code; got {point_id!r}"
    )
    # Must be a valid UUID5 format — will also fail if point_id is still "CHK:..."
    parsed = uuid.UUID(point_id)
    assert parsed.version == 5, (
        f"Qdrant point id must be UUID version 5 for determinism; "
        f"got UUIDv{parsed.version} from {point_id!r}"
    )


def test_qdrant_payload_still_minimal_and_no_text_for_embedding_in_point(
    real_patient_file,
):
    """Confirm that even with UUID point IDs, the Qdrant payload stays minimal (no text)."""
    bundle = normalize_bundle(
        parse_clinical_json(real_patient_file.read_bytes(), real_patient_file.name)
    )
    chunks = build_chunks(bundle)[:1]
    chunk = chunks[0]

    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(
            (
                request.method,
                str(request.url),
                json.loads(request.content) if request.content else None,
            )
        )
        return httpx.Response(200, json={"result": {}})

    client = QdrantClient(
        "http://qdrant.test",
        "clinical_chunks",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    client.upsert_chunks(chunks, [[0.1, 0.2]])

    upsert = next(
        body
        for method, url, body in requests
        if method == "PUT"
        and url.endswith("/collections/clinical_chunks/points?wait=true")
    )
    payload = upsert["points"][0]["payload"]

    assert set(payload) == ALLOWED_QDRANT_PAYLOAD_FIELDS, (
        f"Payload must contain exactly the allowed fields; got {set(payload)}"
    )
    assert "text_for_llm" not in payload
    assert "text_for_embedding" not in payload
    assert "raw_json" not in payload
    # chunk_ref_code stays in the payload as a searchable field
    assert payload["chunk_ref_code"] == chunk.chunk_ref_code


def test_postgres_stores_qdrant_point_id_as_uuid_not_chunk_ref(real_patient_file):
    """The qdrant_point_id column in clinical_chunks must store a UUID, not the chunk_ref_code."""
    bundle = normalize_bundle(
        parse_clinical_json(real_patient_file.read_bytes(), real_patient_file.name)
    )
    chunks = build_chunks(bundle)[:1]
    chunk = chunks[0]

    captured_params = []

    def fake_execute(sql, params):
        captured_params.append(params)

    fake_cursor = MagicMock()
    fake_cursor.execute = fake_execute
    fake_cursor.__enter__.return_value = fake_cursor

    fake_conn = MagicMock()
    fake_conn.__enter__.return_value = fake_conn
    fake_conn.cursor.return_value = fake_cursor

    with patch.object(PostgresRepository, "_connect", return_value=fake_conn):
        repo = PostgresRepository("fake_dsn")
        repo.upsert_chunks(chunks)

    assert len(captured_params) == 1, "Expected one execute call"
    params = captured_params[0]
    # The 14-column INSERT has qdrant_point_id as the last parameter
    qdrant_point_id = params[-1]

    # Must NOT be the chunk_ref_code — currently fails because production stores chunk.chunk_ref_code
    assert qdrant_point_id != chunk.chunk_ref_code, (
        f"qdrant_point_id stored in clinical_chunks should be a UUID derived from chunk identity, "
        f"not the chunk_ref_code; got {qdrant_point_id!r}"
    )
    # Must be a valid UUID string
    parsed = uuid.UUID(qdrant_point_id)
    assert str(parsed) == qdrant_point_id, (
        f"qdrant_point_id must be a valid UUID string; got {qdrant_point_id!r}"
    )


def test_qdrant_upsert_is_idempotent_for_duplicate_chunks(real_patient_file):
    """Re-upserting the same chunks must use identical point IDs so Qdrant updates
    existing points instead of creating duplicates.
    """
    bundle = normalize_bundle(
        parse_clinical_json(real_patient_file.read_bytes(), real_patient_file.name)
    )
    chunks = build_chunks(bundle)[:3]

    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(
            (
                request.method,
                str(request.url),
                json.loads(request.content) if request.content else None,
            )
        )
        return httpx.Response(200, json={"result": {"operation_id": 1}})

    client = QdrantClient(
        "http://qdrant.test",
        "clinical_chunks",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    embeddings = [[0.1, 0.2] for _ in chunks]
    client.upsert_chunks(chunks, embeddings)
    client.upsert_chunks(chunks, embeddings)

    upserts = [
        body
        for method, url, body in requests
        if method == "PUT"
        and url.endswith("/collections/clinical_chunks/points?wait=true")
    ]
    assert len(upserts) == 2, "Expected two upsert calls for duplicate ingestion"

    first_ids = [point["id"] for point in upserts[0]["points"]]
    second_ids = [point["id"] for point in upserts[1]["points"]]

    assert first_ids == second_ids, (
        "Duplicate chunk upserts must reuse deterministic point IDs; "
        f"first={first_ids}, second={second_ids}"
    )
    assert len(set(first_ids)) == len(first_ids), (
        "Point IDs within a single upsert must be unique"
    )
