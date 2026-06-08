from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    postgres_dsn: str = "postgresql://app:app@postgres:5432/graph_rag"
    qdrant_url: str = "http://qdrant:6333"
    qdrant_collection: str = "clinical_chunks"
    neo4j_uri: str = "bolt://neo4j:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "neo4jpass"
    openai_base_url: str = "http://host.docker.internal:20218/v1"
    openai_api_key: str = "placeholder"
    openai_model: str = "placeholder-chat-model"
    embedding_base_url: str = "http://host.docker.internal:20218/v1"
    embedding_api_key: str = "placeholder"
    embedding_model: str = "BAAI/bge-m3"
    reranker_base_url: str = "http://host.docker.internal:20218/v1"
    reranker_api_key: str = "placeholder"
    reranker_model: str = "placeholder-reranker-or-llm"
    fact_extractor_model: str = "placeholder-small-llm"
    router_model: str = "placeholder-small-llm"
    hyde_model: str = "placeholder-small-llm"
    langflow_url: str = "http://langflow:7860"
    langflow_api_key: str = ""
    langflow_chat_flow_id: str = ""
    langflow_ingest_flow_id: str = ""
    langflow_use_flow_for_chat: bool = False
    langflow_use_flow_for_ingest: bool = False
    hybrid_search_enabled: bool = False
    examinations_dir: str = "/app/examinations"
    enable_startup_ingest: bool = False
    tenant_id: str = "default"


def get_settings() -> Settings:
    def as_bool(name: str, default: bool) -> bool:
        return os.getenv(name, str(default)).lower() in {"1", "true", "yes", "on"}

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
        reranker_base_url=os.getenv("RERANKER_BASE_URL", Settings.reranker_base_url),
        reranker_api_key=os.getenv("RERANKER_API_KEY", Settings.reranker_api_key),
        reranker_model=os.getenv("RERANKER_MODEL", Settings.reranker_model),
        fact_extractor_model=os.getenv(
            "FACT_EXTRACTOR_MODEL", Settings.fact_extractor_model
        ),
        router_model=os.getenv("ROUTER_MODEL", Settings.router_model),
        hyde_model=os.getenv("HYDE_MODEL", Settings.hyde_model),
        langflow_url=os.getenv("LANGFLOW_URL", Settings.langflow_url),
        langflow_api_key=os.getenv("LANGFLOW_API_KEY", Settings.langflow_api_key),
        langflow_chat_flow_id=os.getenv(
            "LANGFLOW_CHAT_FLOW_ID", Settings.langflow_chat_flow_id
        ),
        langflow_ingest_flow_id=os.getenv(
            "LANGFLOW_INGEST_FLOW_ID", Settings.langflow_ingest_flow_id
        ),
        langflow_use_flow_for_chat=as_bool(
            "LANGFLOW_USE_FLOW_FOR_CHAT", Settings.langflow_use_flow_for_chat
        ),
        langflow_use_flow_for_ingest=as_bool(
            "LANGFLOW_USE_FLOW_FOR_INGEST", Settings.langflow_use_flow_for_ingest
        ),
        hybrid_search_enabled=as_bool(
            "HYBRID_SEARCH_ENABLED", Settings.hybrid_search_enabled
        ),
        examinations_dir=os.getenv("EXAMINATIONS_DIR", Settings.examinations_dir),
        enable_startup_ingest=as_bool(
            "ENABLE_STARTUP_INGEST", Settings.enable_startup_ingest
        ),
        tenant_id=os.getenv("TENANT_ID", Settings.tenant_id),
    )
