from __future__ import annotations

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from clinical_rag.api import create_app
from clinical_rag.clients import (
    LangflowClient,
    OpenAIEmbeddingClient,
    OpenAILLMClient,
    QdrantClient,
)
from clinical_rag.config import Settings
from clinical_rag.ingestion import IngestionService
from clinical_rag.parser import parse_clinical_json
from clinical_rag.query_pipeline import QueryPipeline


class RecordingPostgresRepository:
    def __init__(self):
        self.raw_files = []
        self.runs = {}
        self.bundles = []
        self.chunks = []
        self.facts = []

    def save_raw_file(
        self,
        *,
        file_ref_code,
        filename,
        tenant_id,
        patient_ref_code,
        content_sha256,
        raw_json,
    ):
        self.raw_files.append(locals())

    def create_ingestion_run(
        self, ingestion_run_ref_code, file_ref_code, status="processing"
    ):
        self.runs[ingestion_run_ref_code] = {
            "ingestion_run_ref_code": ingestion_run_ref_code,
            "file_ref_code": file_ref_code,
            "status": status,
        }

    def update_ingestion_run(
        self, ingestion_run_ref_code, *, status, error_message=None, counters=None
    ):
        self.runs[ingestion_run_ref_code].update(
            {
                "status": status,
                "error_message": error_message,
                "counters": counters or {},
            }
        )

    def get_ingestion_run(self, ingestion_run_ref_code):
        return self.runs.get(ingestion_run_ref_code)

    def upsert_normalized_bundle(self, bundle, file_ref_code):
        self.bundles.append((bundle, file_ref_code))

    def upsert_chunks(self, chunks):
        self.chunks.extend(chunks)

    def fetch_chunks(self, chunk_ref_codes):
        return [
            chunk for chunk in self.chunks if chunk.chunk_ref_code in chunk_ref_codes
        ]

    def latest_graph_evidence(self, patient_ref_code, route_plan):
        return [
            {
                "source": "postgres",
                "patient_ref_code": patient_ref_code,
                "summary": "structured evidence",
            }
        ]

    def active_facts(self, patient_ref_code):
        return self.facts

    def save_chat_message(self, *args, **kwargs):
        return None

    def upsert_patient_facts(self, facts):
        self.facts.extend(facts)


class RecordingEmbedder:
    def __init__(self):
        self.texts = []

    def embed_texts(self, texts):
        self.texts.extend(texts)
        return [[0.1, 0.2, 0.3] for _ in texts]


class RecordingQdrant:
    def __init__(self):
        self.collection_created = False
        self.points = []

    def ensure_collection(self, vector_size):
        self.collection_created = vector_size == 3

    def upsert_chunks(self, chunks, embeddings):
        self.points.extend(zip(chunks, embeddings))

    def search(self, *args, **kwargs):
        chunk = self.points[0][0]
        return [
            {
                "chunk_ref_code": chunk.chunk_ref_code,
                "score": 0.91,
                "payload": {"chunk_ref_code": chunk.chunk_ref_code},
            }
        ]


class RecordingNeo4j:
    def __init__(self):
        self.graphs = []
        self.facts = []

    def apply_constraints(self):
        return None

    def upsert_graph(self, graph):
        self.graphs.append(graph)

    def upsert_fact_nodes(self, facts):
        self.facts.extend(facts)


class DeterministicLLM:
    def complete_json(self, system_prompt, user_prompt):
        if "facts" in system_prompt.lower():
            return {"facts": [], "rejected": []}
        return {
            "intent": "general_rag",
            "patient_ref_code": None,
            "time_scope": "unspecified",
            "entities": [],
            "use_neo4j": False,
            "use_qdrant": True,
            "use_hyde": False,
            "chunk_types": ["encounter_overview"],
            "prompt_name": "clinical_summary_prompt",
            "confidence": 0.8,
            "reasoning_summary": "semantic query",
        }

    def complete_text(self, system_prompt, user_prompt):
        return "Answer grounded in retrieved clinical evidence."


def test_ingestion_service_persists_and_indexes_real_json(real_patient_file):
    pg = RecordingPostgresRepository()
    embedder = RecordingEmbedder()
    qdrant = RecordingQdrant()
    neo4j = RecordingNeo4j()
    service = IngestionService(pg, embedder, qdrant, neo4j, tenant_id="default")

    result = service.ingest_file(real_patient_file.read_bytes(), real_patient_file.name)

    assert result["status"] == "succeeded"
    assert pg.raw_files and pg.bundles and pg.chunks
    assert embedder.texts == [chunk.text_for_embedding for chunk in pg.chunks]
    assert qdrant.collection_created is True
    assert qdrant.points
    payload_keys = set(qdrant.points[0][0].__dict__) - {
        "text_for_llm",
        "text_for_embedding",
        "content_sha256",
    }
    assert "raw_json" not in payload_keys
    assert neo4j.graphs


def test_api_uses_repository_backed_ingestion_status_and_directory_endpoint(
    real_patient_file, tmp_path
):
    pg = RecordingPostgresRepository()
    service = IngestionService(
        pg,
        RecordingEmbedder(),
        RecordingQdrant(),
        RecordingNeo4j(),
        tenant_id="default",
    )
    app = create_app(
        ingestion_service=service,
        query_pipeline=QueryPipeline(
            pg,
            RecordingQdrant(),
            RecordingEmbedder(),
            DeterministicLLM(),
            DeterministicLLM(),
            DeterministicLLM(),
        ),
    )
    client = TestClient(app)

    with real_patient_file.open("rb") as handle:
        upload = client.post(
            "/api/v1/clinical-files/upload",
            files={"file": (real_patient_file.name, handle, "application/json")},
        )
    body = upload.json()
    assert upload.status_code == 202
    assert pg.get_ingestion_run(body["ingestion_run_ref_code"])["status"] == "succeeded"

    status = client.get(f"/api/v1/ingestion-runs/{body['ingestion_run_ref_code']}")
    assert status.json()["status"] == "succeeded"

    target = tmp_path / real_patient_file.name
    target.write_bytes(real_patient_file.read_bytes())
    app.state.settings = Settings(examinations_dir=str(tmp_path))
    directory = client.post("/api/v1/clinical-files/ingest-directory")
    assert directory.status_code == 200
    assert directory.json()["runs"]


def test_openai_embedding_client_calls_configured_endpoint():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200, json={"data": [{"embedding": [0.1, 0.2]}, {"embedding": [0.3, 0.4]}]}
        )

    client = OpenAIEmbeddingClient(
        "http://embed.test/v1",
        "secret",
        "BAAI/bge-m3",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    vectors = client.embed_texts(["a", "b"])

    assert vectors == [[0.1, 0.2], [0.3, 0.4]]
    assert seen["url"] == "http://embed.test/v1/embeddings"
    assert seen["auth"] == "Bearer secret"
    assert seen["body"]["model"] == "BAAI/bge-m3"


def test_qdrant_client_creates_collection_indexes_and_upserts_minimal_payload(
    first_exam,
):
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

    parsed = parse_clinical_json(json.dumps([first_exam]).encode(), "one.json")
    from clinical_rag.chunks import build_chunks
    from clinical_rag.normalizer import normalize_bundle

    chunks = build_chunks(normalize_bundle(parsed))[:1]
    client = QdrantClient(
        "http://qdrant.test",
        "clinical_chunks",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    client.ensure_collection(2)
    client.upsert_chunks(chunks, [[0.1, 0.2]])

    assert any(
        method == "PUT" and url.endswith("/collections/clinical_chunks")
        for method, url, _ in requests
    )
    upsert = next(
        body
        for method, url, body in requests
        if method == "PUT"
        and url.endswith("/collections/clinical_chunks/points?wait=true")
    )
    payload = upsert["points"][0]["payload"]
    assert set(payload) == {
        "tenant_id",
        "patient_ref_code",
        "chunk_ref_code",
        "chunk_type",
        "date",
        "source_ref_type",
        "source_ref_code",
        "parent_ref_code",
        "examination_ref_code",
        "is_abnormal",
    }
    assert "text_for_llm" not in json.dumps(payload)


def test_query_pipeline_uses_retrieval_not_placeholder(real_patient_file):
    pg = RecordingPostgresRepository()
    qdrant = RecordingQdrant()
    service = IngestionService(
        pg, RecordingEmbedder(), qdrant, RecordingNeo4j(), tenant_id="default"
    )
    service.ingest_file(real_patient_file.read_bytes(), real_patient_file.name)
    pipeline = QueryPipeline(
        pg,
        qdrant,
        RecordingEmbedder(),
        DeterministicLLM(),
        DeterministicLLM(),
        DeterministicLLM(),
    )

    result = pipeline.answer("Tóm tắt bệnh gan", patient_ref_code="DR180001474")

    assert result["evidence"]
    assert "placeholder" not in result["answer"].lower()
    assert "Clinical evidence" in result["answer"]


def test_langflow_client_reports_missing_flow_and_calls_run_endpoint():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(
            (
                request.method,
                str(request.url),
                json.loads(request.content) if request.content else None,
            )
        )
        if request.url.path.endswith("/flows"):
            return httpx.Response(200, json=[])
        return httpx.Response(200, json={"result": "ok"})

    client = LangflowClient(
        "http://langflow.test",
        "key",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert client.list_flows() == []
    assert client.run_flow("flow-1", {"query": "hi"}) == {"result": "ok"}
    assert any(url.endswith("/api/v1/run/flow-1") for _, url, _ in calls)


def test_llm_client_calls_chat_completions_and_parses_json():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["model"] == "router-small"
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"intent":"general_rag"}'}}]},
        )

    client = OpenAILLMClient(
        "http://llm.test/v1",
        "secret",
        "router-small",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert client.complete_json("system", "user") == {"intent": "general_rag"}
