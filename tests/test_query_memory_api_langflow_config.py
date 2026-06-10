from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from clinical_rag.api import create_app
from clinical_rag.config import Settings, get_settings
from clinical_rag.facts import extract_fact_candidates
from clinical_rag.langflow_contracts import load_component_contracts
from clinical_rag.prompting import synthesize_answer_sections
from clinical_rag.router import route_query
from clinical_rag.ingestion import IngestionService
from clinical_rag.query_pipeline import QueryPipeline
from tests.test_e2e_service_contracts import (
    DeterministicLLM,
    RecordingEmbedder,
    RecordingNeo4j,
    RecordingPostgresRepository,
    RecordingQdrant,
)


def test_config_defaults_match_env_contract(monkeypatch):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("EMBEDDING_BASE_URL", raising=False)
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    monkeypatch.delenv("QDRANT_COLLECTION", raising=False)

    settings = get_settings()
    assert settings.openai_base_url == "http://host.docker.internal:20218/v1"
    assert settings.embedding_base_url == "http://host.docker.internal:20218/v1"
    assert settings.embedding_model.lower() == "baai/bge-m3"
    assert settings.qdrant_collection == "clinical_chunks"


def test_config_has_hybrid_search_enabled_explicit(monkeypatch):
    """Settings must expose hybrid_search_enabled with an explicit default of False.

    Production currently lacks this field — the test fails until it is added.
    """
    # The Settings dataclass must declare the field — currently missing
    assert hasattr(Settings, "hybrid_search_enabled"), (
        "Settings must have a `hybrid_search_enabled` field"
    )
    # Default must be False (hybrid search disabled by default)
    assert Settings.hybrid_search_enabled is False, (
        "hybrid_search_enabled must default to False"
    )
    # Must be configurable via env var
    monkeypatch.setenv("HYBRID_SEARCH_ENABLED", "true")
    settings = get_settings()
    assert settings.hybrid_search_enabled is True, (
        "HYBRID_SEARCH_ENABLED=true must enable hybrid search"
    )
    # .env.example must document the variable
    env_example = Path(__file__).resolve().parents[1] / ".env.example"
    content = env_example.read_text(encoding="utf-8")
    assert "HYBRID_SEARCH_ENABLED" in content, (
        ".env.example must include HYBRID_SEARCH_ENABLED"
    )


def test_router_uses_structured_paths_and_hyde_only_for_broad_semantic_queries():
    lab_route = route_query(
        "HbA1c của bệnh nhân này qua thời gian thế nào?", patient_ref_code="DR180001474"
    )
    assert lab_route.intent == "lab"
    assert lab_route.use_neo4j is True
    assert lab_route.use_hyde is False
    assert lab_route.patient_ref_code == "DR180001474"

    imaging_route = route_query(
        "Tóm tắt tình trạng bệnh gan và điểm cần lưu ý", patient_ref_code="DR180001474"
    )
    assert imaging_route.use_qdrant is True
    assert imaging_route.use_hyde is True
    assert (
        "imaging_report" in imaging_route.chunk_types
        or "condition_timeline" in imaging_route.chunk_types
    )


def test_fact_extractor_keeps_only_explicit_durable_patient_personalization():
    messages = [
        {
            "role": "user",
            "content": "Tôi thường quên uống thuốc buổi tối và muốn câu trả lời dạng checklist ngắn.",
        },
        {"role": "assistant", "content": "Có thể bạn bị trầm cảm."},
    ]
    facts = extract_fact_candidates("DR180001474", messages)

    assert {fact.fact_type for fact in facts} >= {"adherence", "communication"}
    assert all(fact.patient_ref_code == "DR180001474" for fact in facts)
    assert not any("trầm cảm" in fact.content.lower() for fact in facts)


def test_answer_sections_separate_evidence_memory_and_interpretation():
    answer = synthesize_answer_sections(
        clinical_evidence=["Encounter HSKBNT20260320083027343: Viêm gan B mạn tính"],
        structured_measurements=["ALT 22.90 U/l"],
        personalization_memory=["Prefers short checklist advice"],
        model_interpretation="Các chỉ số men gan trong giới hạn nguồn cung cấp.",
    )
    assert "Clinical evidence" in answer
    assert "Structured measurements" in answer
    assert "Personalization memory" in answer
    assert "Model interpretation" in answer


def test_fastapi_contract_upload_status_and_query(real_patient_file):
    pg = RecordingPostgresRepository()
    qdrant = RecordingQdrant()
    ingestion = IngestionService(
        pg, RecordingEmbedder(), qdrant, RecordingNeo4j(), tenant_id="default"
    )
    pipeline = QueryPipeline(
        pg,
        qdrant,
        RecordingEmbedder(),
        DeterministicLLM(),
        DeterministicLLM(),
        DeterministicLLM(),
    )
    app = create_app(ingestion_service=ingestion, query_pipeline=pipeline)
    client = TestClient(app)

    with real_patient_file.open("rb") as handle:
        upload = client.post(
            "/api/v1/clinical-files/upload",
            files={"file": (real_patient_file.name, handle, "application/json")},
        )
    assert upload.status_code == 202
    body = upload.json()
    assert body["file_ref_code"]
    assert body["ingestion_run_ref_code"]
    assert body["status"] in {"queued", "processing", "succeeded", "failed"}

    status = client.get(f"/api/v1/ingestion-runs/{body['ingestion_run_ref_code']}")
    assert status.status_code == 200

    query = client.post(
        "/api/v1/chat/query",
        json={"query": "HbA1c mới nhất?", "patient_ref_code": "DR180001474"},
    )
    assert query.status_code == 200
    assert {"answer", "route_plan", "evidence"}.issubset(query.json())


def test_langflow_contracts_are_grouped_by_mental_model_and_importable():
    contracts = load_component_contracts()
    assert "ClinicalJsonParser" in contracts
    assert contracts["ClinicalJsonParser"]["category"] == "Clinical RAG / Ingestion"
    assert contracts["ClinicalQueryRouter"]["category"] == "Clinical RAG / Query"
    assert contracts["FactExtractor"]["category"] == "Clinical RAG / Memory"

    from langflow.custom_components.clinical_rag.ingestion.ingestion_parser import (
        ClinicalJsonParser,
    )
    from langflow.custom_components.clinical_rag.query.query_router import ClinicalQueryRouter
    from langflow.custom_components.clinical_rag.memory.fact_memory import FactExtractor

    assert ClinicalJsonParser().display_name == "ClinicalJsonParser"
    assert ClinicalQueryRouter().display_name == "ClinicalQueryRouter"
    assert FactExtractor().display_name == "FactExtractor"
