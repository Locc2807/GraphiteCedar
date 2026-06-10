"""FastAPI application factory — Langflow-centric."""
from __future__ import annotations

from fastapi import FastAPI

from .routes import chat, flows, health, ingestion

from config.clients import (
    Neo4jClient,
    QdrantClient,
)
from config.config import Settings, get_settings
from ingestion.postgres_repo import PostgresRepository

from langflow_sdk import Client as LangflowClient


def build_services(settings: Settings) -> tuple[
    LangflowClient,
    PostgresRepository,
    QdrantClient,
    Neo4jClient,
]:
    """Construct the Langflow SDK client plus health-check clients."""
    langflow = LangflowClient(
        settings.langflow_url,
        api_key=settings.langflow_api_key,
        timeout=300.0,
    )
    postgres = PostgresRepository(settings.postgres_dsn)
    qdrant = QdrantClient(settings.qdrant_url, settings.qdrant_collection)
    neo4j = Neo4jClient(
        settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password
    )
    return langflow, postgres, qdrant, neo4j


def create_app(
    *,
    settings: Settings | None = None,
    langflow_client: LangflowClient | None = None,
) -> FastAPI:
    settings = settings or get_settings()

    app = FastAPI(title="Clinical Graph RAG API")
    app.state.settings = settings

    if langflow_client is None:
        try:
            built = build_services(settings)
            langflow_client = built[0]
            app.state.postgres = built[1]
            app.state.qdrant = built[2]
            app.state.neo4j = built[3]
        except Exception as exc:
            app.state.startup_error = str(exc)
    app.state.langflow_client = langflow_client

    app.include_router(health.router)
    app.include_router(ingestion.router)
    app.include_router(chat.router)
    app.include_router(flows.router)

    return app


app = create_app()