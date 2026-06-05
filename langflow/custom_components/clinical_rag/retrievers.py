from __future__ import annotations

from clinical_rag.clients import OpenAIEmbeddingClient, QdrantClient
from clinical_rag.config import get_settings
from clinical_rag.postgres_repo import PostgresRepository

from .base import DataInput, Output, StrInput, ThinComponent


class PatientResolver(ThinComponent):
    display_name = "Patient Resolver"
    name = "PatientResolver"
    description = "Resolve target patient from explicit input/session context."
    icon = "user"
    category = "Clinical RAG / Query"
    inputs = [
        StrInput(
            name="user_query",
            display_name="User Query",
            info="The user's natural language query.",
        ),
        StrInput(
            name="explicit_patient_ref_code",
            display_name="Explicit Patient Ref Code",
            info="Explicit patient reference if known.",
            required=False,
        ),
    ]
    outputs = [
        Output(display_name="Patient Ref Code", name="patient_ref_code", method="run"),
        Output(display_name="Confidence", name="confidence", method="run"),
    ]

    def run(self, user_query, explicit_patient_ref_code=None):
        return {
            "patient_ref_code": explicit_patient_ref_code,
            "confidence": 1.0 if explicit_patient_ref_code else 0.0,
        }


class Neo4jClinicalRetriever(ThinComponent):
    display_name = "Neo4j Clinical Retriever"
    name = "Neo4jClinicalRetriever"
    description = "Execute parameterized Cypher templates for trends, latest facts, timelines, medications, memory facts."
    icon = "network"
    category = "Clinical RAG / Query"
    inputs = [
        DataInput(
            name="route_plan",
            display_name="Route Plan",
            info="Structured route plan from the query router.",
        ),
    ]
    outputs = [Output(display_name="Graph Results", name="graph_results", method="run")]

    def run(self, route_plan):
        settings = get_settings()
        repo = PostgresRepository(settings.postgres_dsn)
        return repo.latest_graph_evidence(route_plan.patient_ref_code, route_plan)


class QdrantHybridRetriever(ThinComponent):
    display_name = "Qdrant Hybrid Retriever"
    name = "QdrantHybridRetriever"
    description = (
        "Dense+sparse retrieval with payload filters; return chunk_ref_code and score."
    )
    icon = "search"
    category = "Clinical RAG / Query"
    inputs = [
        DataInput(
            name="route_plan",
            display_name="Route Plan",
            info="Structured route plan from the query router.",
        ),
        StrInput(
            name="query_text",
            display_name="Query Text",
            info="The query text to embed and search.",
        ),
        StrInput(
            name="hyde_text",
            display_name="HyDE Text",
            info="Optional hypothetical document text.",
            required=False,
        ),
    ]
    outputs = [Output(display_name="Candidates", name="candidates", method="run")]

    def run(self, route_plan, query_text, hyde_text=None):
        settings = get_settings()
        text_to_embed = hyde_text or query_text
        embedder = OpenAIEmbeddingClient(
            settings.embedding_base_url,
            settings.embedding_api_key,
            settings.embedding_model,
        )
        vectors = embedder.embed_texts([text_to_embed]) if text_to_embed else [[]]
        query_vector = vectors[0] if vectors else []
        qdrant_client = QdrantClient(settings.qdrant_url, settings.qdrant_collection)
        return qdrant_client.search(
            query_vector,
            patient_ref_code=route_plan.patient_ref_code,
            chunk_types=route_plan.chunk_types,
        )


class FactMemoryRetriever(ThinComponent):
    display_name = "Fact Memory Retriever"
    name = "FactMemoryRetriever"
    description = "Retrieve active personalization facts for the patient."
    icon = "brain"
    category = "Clinical RAG / Memory"
    inputs = [
        StrInput(
            name="patient_ref_code",
            display_name="Patient Ref Code",
            info="Patient reference code.",
        ),
    ]
    outputs = [Output(display_name="Memory Facts", name="memory_facts", method="run")]

    def run(self, patient_ref_code):
        settings = get_settings()
        repo = PostgresRepository(settings.postgres_dsn)
        return repo.active_facts(patient_ref_code)
