from __future__ import annotations

import json
from typing import Any

import pytest

from clinical_rag.clients import ExternalServiceError
from clinical_rag.models import ClinicalChunk, RoutePlan
from clinical_rag.query_pipeline import QueryPipeline
from tests.test_e2e_service_contracts import (
    DeterministicLLM,
    RecordingEmbedder,
    RecordingNeo4j,
    RecordingPostgresRepository,
    RecordingQdrant,
)


class SpyLLM(DeterministicLLM):
    """Records every complete_text / complete_json call."""

    def __init__(self, json_response=None, text_response="Model-backed answer."):
        self.calls: list[tuple[str, str, str]] = []
        self._json = json_response
        self._text = text_response

    def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        self.calls.append(("complete_json", system_prompt, user_prompt))
        if self._json is not None:
            return self._json
        return super().complete_json(system_prompt, user_prompt)

    def complete_text(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append(("complete_text", system_prompt, user_prompt))
        return self._text


class BrokenLLM(DeterministicLLM):
    """Always raises ExternalServiceError."""

    def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        raise ExternalServiceError("reranker model unavailable")

    def complete_text(self, system_prompt: str, user_prompt: str) -> str:
        raise ExternalServiceError("llm model unavailable")


class ChatRecordingPostgres(RecordingPostgresRepository):
    """Records save_chat_message invocations."""

    def __init__(self):
        super().__init__()
        self.chat_messages: list[tuple] = []

    def save_chat_message(self, session_ref_code, patient_ref_code, role, content):
        self.chat_messages.append((session_ref_code, patient_ref_code, role, content))


class FactRecordingNeo4j(RecordingNeo4j):
    """Records upsert_fact_nodes invocations."""

    def __init__(self):
        super().__init__()
        self.fact_upserts: list[list] = []

    def upsert_fact_nodes(self, facts):
        self.fact_upserts.append(facts)
        super().upsert_fact_nodes(facts)


class Neo4jRecordingPostgres(RecordingPostgresRepository):
    """Postgres that does NOT return graph evidence so Neo4j must be used."""

    def latest_graph_evidence(self, patient_ref_code, route_plan):
        return []


# ---------------------------------------------------------------------------
# 1. HyDE generation
# ---------------------------------------------------------------------------


def test_query_pipeline_calls_llm_for_hyde_when_route_use_hyde_true():
    """When route.use_hyde=True, an LLM complete_text call must generate
    retrieval text before the embedder is invoked.

    Currently fails because QueryPipeline never calls any LLM for HyDE;
    it embeds the raw user query directly.
    """
    pg = ChatRecordingPostgres()
    qdrant = RecordingQdrant()
    embedder = RecordingEmbedder()

    # Router returns use_hyde=True (broad semantic query)
    router_llm = SpyLLM(
        json_response={
            "intent": "timeline",
            "patient_ref_code": "DR180001474",
            "time_scope": "all",
            "entities": [],
            "use_neo4j": True,
            "use_qdrant": True,
            "use_hyde": True,
            "chunk_types": ["encounter_overview", "imaging_report"],
            "prompt_name": "condition_timeline_prompt",
            "confidence": 0.9,
            "reasoning_summary": "semantic query",
        }
    )
    reranker_llm = SpyLLM()
    fact_llm = SpyLLM(json_response={"facts": []})

    # Seed a chunk so Qdrant search does not crash on empty points
    chunk = ClinicalChunk(
        chunk_ref_code="CHK_HYDE",
        tenant_id="default",
        patient_ref_code="DR180001474",
        examination_ref_code="HSKBNT001",
        chunk_type="encounter_overview",
        source_ref_type="examination",
        source_ref_code="HSKBNT001",
        parent_ref_code=None,
        date="2024-01-01",
        is_abnormal=False,
        text_for_embedding="summary",
        text_for_llm="Patient has chronic hepatitis B.",
        content_sha256="abc",
    )
    qdrant.points.append((chunk, [0.1, 0.2, 0.3]))

    pipeline = QueryPipeline(pg, qdrant, embedder, router_llm, reranker_llm, fact_llm)
    pipeline.answer("Tóm tắt tình trạng bệnh gan", patient_ref_code="DR180001474")

    # One of the LLMs must have been asked to generate a HyDE retrieval text
    # before embedding.  We look for a complete_text call that mentions the query.
    hyde_calls = [
        call
        for call in router_llm.calls + reranker_llm.calls + fact_llm.calls
        if call[0] == "complete_text" and "bệnh gan" in call[2]
    ]
    assert hyde_calls, (
        "Expected an LLM complete_text call for HyDE generation before embedding, "
        "but none was recorded."
    )


# ---------------------------------------------------------------------------
# 2. Model-backed answer synthesis
# ---------------------------------------------------------------------------


def test_query_pipeline_uses_model_backed_answer_synthesis():
    """Answer synthesis must be model-backed (complete_text), not local
    synthesize_answer_sections.

    Currently fails because QueryPipeline.answer calls synthesize_answer_sections
    directly and never invokes an LLM for answer generation.
    """
    pg = ChatRecordingPostgres()
    qdrant = RecordingQdrant()
    embedder = RecordingEmbedder()

    answer_llm = SpyLLM(text_response="Model-backed synthesized answer.")
    router_llm = SpyLLM(
        json_response={
            "intent": "general_rag",
            "patient_ref_code": "DR180001474",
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
    )
    reranker_llm = SpyLLM()
    fact_llm = SpyLLM(json_response={"facts": []})

    # Production QueryPipeline does not accept answer_llm, so we cannot inject it.
    # The test therefore asserts that the constructor *should* accept it and use it.
    # This will fail with TypeError until the signature is updated.
    try:
        pipeline = QueryPipeline(
            pg, qdrant, embedder, router_llm, reranker_llm, fact_llm, answer_llm
        )
    except TypeError as exc:
        pytest.fail(
            f"QueryPipeline must accept an answer_llm parameter for model-backed synthesis: {exc}"
        )

    result = pipeline.answer("Tóm tắt bệnh gan", patient_ref_code="DR180001474")

    answer_calls = [c for c in answer_llm.calls if c[0] == "complete_text"]
    assert answer_calls, (
        "Expected answer_llm.complete_text to be called for model-backed synthesis, "
        "but no call was recorded."
    )
    assert result["answer"] == "Model-backed synthesized answer."


# ---------------------------------------------------------------------------
# 3. Reranker fallback visibility
# ---------------------------------------------------------------------------


def test_reranker_fallback_is_explicit_when_model_unavailable():
    """When the reranker LLM is unavailable, the fallback must be explicit
    (logged or marked) rather than silently applying a default score of 0.5.

    Currently fails because _rank catches the exception silently and assigns
    score=0.5 to every chunk without any visible indicator.
    """
    pg = ChatRecordingPostgres()
    qdrant = RecordingQdrant()
    embedder = RecordingEmbedder()

    # Seed one chunk so _rank has something to process
    chunk = ClinicalChunk(
        chunk_ref_code="CHK_001",
        tenant_id="default",
        patient_ref_code="DR180001474",
        examination_ref_code="HSKBNT001",
        chunk_type="encounter_overview",
        source_ref_type="examination",
        source_ref_code="HSKBNT001",
        parent_ref_code=None,
        date="2024-01-01",
        is_abnormal=False,
        text_for_embedding="summary",
        text_for_llm="Patient has chronic hepatitis B.",
        content_sha256="abc",
    )
    qdrant.points.append((chunk, [0.1, 0.2, 0.3]))

    router_llm = SpyLLM(
        json_response={
            "intent": "general_rag",
            "patient_ref_code": "DR180001474",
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
    )
    reranker_llm = BrokenLLM()
    fact_llm = SpyLLM(json_response={"facts": []})

    pipeline = QueryPipeline(pg, qdrant, embedder, router_llm, reranker_llm, fact_llm)
    result = pipeline.answer("Tóm tắt bệnh gan", patient_ref_code="DR180001474")

    # The fallback must be explicit: either a log entry, a marker in the
    # evidence, or an exception.  Silent default score=0.5 is not acceptable.
    for ev in result["evidence"]:
        assert ev.get("reranker_fallback") is not True, (
            "Fallback marker should not be present when reranker works; "
            "this assertion documents the expected contract."
        )

    # The real assertion: when the reranker fails, the evidence must indicate
    # that a fallback occurred, not silently pretend the score is legitimate.
    # Because production silently swallows the error, this test will fail
    # until the pipeline raises, logs, or marks the fallback explicitly.
    assert any(
        ev.get("reranker_fallback") is True or ev.get("score") is None
        for ev in result["evidence"]
    ), (
        "Reranker failure must produce an explicit fallback indicator "
        "(reranker_fallback=True or missing score), not a silent default 0.5."
    )


# ---------------------------------------------------------------------------
# 4. Assistant message persistence
# ---------------------------------------------------------------------------


def test_assistant_message_is_persisted_after_answer_generation():
    """After generating an answer, the assistant message must be saved via
    postgres.save_chat_message with role='assistant'.

    Currently fails because QueryPipeline.answer only saves the user message
    and never persists the assistant response.
    """
    pg = ChatRecordingPostgres()
    qdrant = RecordingQdrant()
    embedder = RecordingEmbedder()

    router_llm = SpyLLM(
        json_response={
            "intent": "general_rag",
            "patient_ref_code": "DR180001474",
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
    )
    reranker_llm = SpyLLM()
    fact_llm = SpyLLM(json_response={"facts": []})

    # Seed a chunk so Qdrant search does not crash on empty points
    chunk = ClinicalChunk(
        chunk_ref_code="CHK_ASSIST",
        tenant_id="default",
        patient_ref_code="DR180001474",
        examination_ref_code="HSKBNT001",
        chunk_type="encounter_overview",
        source_ref_type="examination",
        source_ref_code="HSKBNT001",
        parent_ref_code=None,
        date="2024-01-01",
        is_abnormal=False,
        text_for_embedding="summary",
        text_for_llm="Patient has chronic hepatitis B.",
        content_sha256="abc",
    )
    qdrant.points.append((chunk, [0.1, 0.2, 0.3]))

    pipeline = QueryPipeline(pg, qdrant, embedder, router_llm, reranker_llm, fact_llm)
    result = pipeline.answer("Tóm tắt bệnh gan", patient_ref_code="DR180001474")

    assistant_calls = [c for c in pg.chat_messages if c[2] == "assistant"]
    assert assistant_calls, (
        "Expected save_chat_message to be called with role='assistant' after answer generation, "
        "but only user messages (or none) were recorded."
    )
    # The persisted content should match the generated answer
    assert any(c[3] == result["answer"] for c in assistant_calls), (
        "Persisted assistant message content must match the generated answer."
    )


# ---------------------------------------------------------------------------
# 5. Fact extraction persists to Neo4j FactNode
# ---------------------------------------------------------------------------


def test_fact_extraction_upserts_fact_nodes_to_neo4j():
    """Facts extracted from the query must be persisted to Neo4j via
    neo4j_client.upsert_fact_nodes, not only to PostgreSQL.

    Currently fails because QueryPipeline._extract_facts calls
    postgres.upsert_patient_facts but never touches Neo4j.
    """
    pg = ChatRecordingPostgres()
    qdrant = RecordingQdrant()
    embedder = RecordingEmbedder()
    neo4j = FactRecordingNeo4j()

    fact_llm = SpyLLM(
        json_response={
            "facts": [
                {
                    "fact_type": "adherence",
                    "content": "I often forget evening medication",
                    "normalized_content": "often_forgets_medication",
                    "confidence": 0.86,
                    "sensitivity": "medical",
                }
            ]
        }
    )
    router_llm = SpyLLM(
        json_response={
            "intent": "memory_personalized",
            "patient_ref_code": "DR180001474",
            "time_scope": "unspecified",
            "entities": [],
            "use_neo4j": True,
            "use_qdrant": True,
            "use_hyde": False,
            "chunk_types": ["encounter_overview", "memory_fact"],
            "prompt_name": "personalized_advice_prompt",
            "confidence": 0.8,
            "reasoning_summary": "memory query",
        }
    )
    reranker_llm = SpyLLM()

    # Production QueryPipeline does not accept neo4j, so the constructor call
    # will raise TypeError until the signature is updated.
    try:
        pipeline = QueryPipeline(
            pg, qdrant, embedder, router_llm, reranker_llm, fact_llm, neo4j
        )
    except TypeError as exc:
        pytest.fail(
            f"QueryPipeline must accept a neo4j parameter for FactNode upsert: {exc}"
        )

    pipeline.answer(
        "Tôi thường quên uống thuốc buổi tối",
        patient_ref_code="DR180001474",
        session_ref_code="SESSION_001",
    )

    assert neo4j.fact_upserts, (
        "Expected neo4j.upsert_fact_nodes to be called after fact extraction, "
        "but no calls were recorded."
    )
    facts = neo4j.fact_upserts[0]
    assert any(f.normalized_content == "often_forgets_medication" for f in facts), (
        "Upserted facts must include the extracted normalized fact."
    )


# ---------------------------------------------------------------------------
# 6. Structured retrieval uses Neo4j for exact numeric/timeline queries
# ---------------------------------------------------------------------------


def test_structured_retrieval_uses_neo4j_for_exact_numeric_timeline_queries():
    """When route.use_neo4j=True (e.g. lab trend / timeline queries), structured
    evidence must come from Neo4j, not only from PostgreSQL.

    Currently fails because QueryPipeline.answer calls
    postgres.latest_graph_evidence and never consults a neo4j client.
    """
    pg = Neo4jRecordingPostgres()  # returns empty graph evidence
    qdrant = RecordingQdrant()
    embedder = RecordingEmbedder()
    neo4j = FactRecordingNeo4j()

    # Provide a neo4j method that returns structured evidence
    def neo4j_latest_evidence(patient_ref_code, route_plan):
        return [
            {
                "source": "neo4j",
                "patient_ref_code": patient_ref_code,
                "lab": "HbA1c",
                "value": 6.2,
                "date": "2024-03-01",
            }
        ]

    neo4j.latest_graph_evidence = neo4j_latest_evidence

    router_llm = SpyLLM(
        json_response={
            "intent": "lab",
            "patient_ref_code": "DR180001474",
            "time_scope": "all",
            "entities": ["HbA1c"],
            "use_neo4j": True,
            "use_qdrant": False,
            "use_hyde": False,
            "chunk_types": ["lab_panel", "lab_item_abnormal"],
            "prompt_name": "lab_trend_prompt",
            "confidence": 0.9,
            "reasoning_summary": "exact lab query",
        }
    )
    reranker_llm = SpyLLM()
    fact_llm = SpyLLM(json_response={"facts": []})

    # Production QueryPipeline does not accept neo4j.
    try:
        pipeline = QueryPipeline(
            pg, qdrant, embedder, router_llm, reranker_llm, fact_llm, neo4j
        )
    except TypeError as exc:
        pytest.fail(
            f"QueryPipeline must accept a neo4j parameter for structured retrieval: {exc}"
        )

    result = pipeline.answer(
        "HbA1c của bệnh nhân này qua thời gian thế nào?",
        patient_ref_code="DR180001474",
    )

    # Evidence must contain the Neo4j-structured result, not just postgres fallback
    evidence_str = json.dumps(result["evidence"])
    assert "neo4j" in evidence_str or "HbA1c" in evidence_str, (
        "When use_neo4j=True, structured evidence must come from Neo4j. "
        "Expected Neo4j lab evidence in the result, but got only PostgreSQL fallback."
    )
