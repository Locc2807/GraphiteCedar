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
    )
