"""Application settings loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    # PostgreSQL
    postgres_dsn: str = "postgresql://app:app@postgres:5432/graph_rag"

    # Qdrant
    qdrant_url: str = "http://qdrant:6333"
    qdrant_collection: str = "clinical_chunks"

    # Neo4j
    neo4j_uri: str = "bolt://neo4j:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "password"

    # LLM (OpenAI-compatible)
    openai_base_url: str = "http://host.docker.internal:20128/v1"
    openai_api_key: str = "placeholder"
    openai_model: str = "langflow"

    # Embedding (OpenAI-compatible endpoint; model + dim set via env)
    embedding_base_url: str = "https://integrate.api.nvidia.com/v1"
    embedding_api_key: str = "placeholder"
    embedding_model: str = "nvidia/nv-embed-v1"
    embedding_dimension: int = 4096
    embedding_input_type: str | None = None

    # Reranker (NVIDIA)
    reranker_base_url: str = "https://integrate.api.nvidia.com/v1"
    reranker_api_key: str = "placeholder"
    reranker_model: str = "nvidia/llama-nemotron-rerank-1b-v2"

    # Knowledge Graph & Ontology
    rxnav_url: str = "https://rxnav.nlm.nih.gov/REST"
    clinical_tables_url: str = "https://clinicaltables.nlm.nih.gov/api"
    knowledge_graph_enabled: bool = False

    # Langflow
    langflow_url: str = "http://langflow:7860"
    langflow_api_key: str = ""
    langflow_chat_flow_id: str = ""
    langflow_ingest_flow_id: str = ""
    langflow_use_flow_for_ingest: bool = False

    # Runtime
    examinations_dir: str = "/app/examinations"
    enable_startup_ingest: bool = False

    tenant_id: str = "default"


def _as_bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).lower() in {"1", "true", "yes", "on"}


def get_settings() -> Settings:
    return Settings(
        postgres_dsn=os.getenv("POSTGRES_DSN", Settings.postgres_dsn),
        qdrant_url=os.getenv("QDRANT_URL", Settings.qdrant_url),
        qdrant_collection=os.getenv("QDRANT_COLLECTION", Settings.qdrant_collection),
        neo4j_uri=os.getenv("NEO4J_URI", Settings.neo4j_uri),
        neo4j_user=os.getenv("NEO4J_USER", Settings.neo4j_user),
        neo4j_password=os.getenv("NEO4J_PASSWORD", Settings.neo4j_password),
        openai_base_url=os.getenv("OPENAI_BASE_URL", Settings.openai_base_url),
        openai_api_key=os.getenv("OPENAI_API_KEY", Settings.openai_api_key),
        openai_model=os.getenv("OPENAI_MODEL", Settings.openai_model),
        embedding_base_url=os.getenv("EMBEDDING_BASE_URL", Settings.embedding_base_url),
        embedding_api_key=os.getenv("EMBEDDING_API_KEY", Settings.embedding_api_key),
        embedding_model=os.getenv("EMBEDDING_MODEL", Settings.embedding_model),
        embedding_dimension=int(
            os.getenv("EMBEDDING_DIMENSION", str(Settings.embedding_dimension))
        ),
        embedding_input_type=os.getenv("EMBEDDING_INPUT_TYPE") or None,
        reranker_base_url=os.getenv("RERANKER_BASE_URL", Settings.reranker_base_url),
        reranker_api_key=os.getenv("RERANKER_API_KEY", Settings.reranker_api_key),
        reranker_model=os.getenv("RERANKER_MODEL", Settings.reranker_model),
        rxnav_url=os.getenv("RXNAV_URL", Settings.rxnav_url),
        clinical_tables_url=os.getenv(
            "CLINICAL_TABLES_URL", Settings.clinical_tables_url
        ),
        knowledge_graph_enabled=_as_bool("KNOWLEDGE_GRAPH_ENABLED", False),
        langflow_url=os.getenv("LANGFLOW_URL", Settings.langflow_url),
        langflow_api_key=os.getenv("LANGFLOW_API_KEY", Settings.langflow_api_key),
        langflow_chat_flow_id=os.getenv(
            "LANGFLOW_CHAT_FLOW_ID", Settings.langflow_chat_flow_id
        ),
        langflow_ingest_flow_id=os.getenv(
            "LANGFLOW_INGEST_FLOW_ID", Settings.langflow_ingest_flow_id
        ),
        langflow_use_flow_for_ingest=_as_bool("LANGFLOW_USE_FLOW_FOR_INGEST", False),
        examinations_dir=os.getenv("EXAMINATIONS_DIR", Settings.examinations_dir),
        enable_startup_ingest=_as_bool("ENABLE_STARTUP_INGEST", False),
        tenant_id=os.getenv("TENANT_ID", Settings.tenant_id),
    )
