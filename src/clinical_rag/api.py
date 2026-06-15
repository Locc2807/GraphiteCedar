from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile

from .clients import (
    EmbeddingClient,
    LangflowClient,
    Neo4jClient,
    OpenAILLMClient,
    QdrantClient,
)
from .config import Settings, get_settings
from .ingestion import IngestionService
from .postgres_repo import PostgresRepository
from .query_pipeline import QueryPipeline


def build_services(settings: Settings):
    postgres = PostgresRepository(settings.postgres_dsn)
    embedder = EmbeddingClient(
        settings.embedding_base_url,
        settings.embedding_api_key,
        settings.embedding_model,
    )
    qdrant = QdrantClient(settings.qdrant_url, settings.qdrant_collection)
    neo4j = Neo4jClient(
        settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password
    )
    router_llm = OpenAILLMClient(
        settings.openai_base_url, settings.openai_api_key, settings.router_model
    )
    reranker_llm = OpenAILLMClient(
        settings.reranker_base_url, settings.reranker_api_key, settings.reranker_model
    )
    fact_llm = OpenAILLMClient(
        settings.openai_base_url, settings.openai_api_key, settings.fact_extractor_model
    )
    answer_llm = OpenAILLMClient(
        settings.openai_base_url, settings.openai_api_key, settings.openai_model
    )
    ingestion_service = IngestionService(
        postgres, embedder, qdrant, neo4j, tenant_id=settings.tenant_id
    )
    query_pipeline = QueryPipeline(
        postgres,
        qdrant,
        embedder,
        router_llm,
        reranker_llm,
        fact_llm,
        answer_llm=answer_llm,
        neo4j=neo4j,
    )
    langflow = LangflowClient(settings.langflow_url, settings.langflow_api_key)
    return ingestion_service, query_pipeline, langflow, postgres, qdrant, neo4j


def create_app(
    *,
    settings: Settings | None = None,
    ingestion_service=None,
    query_pipeline=None,
    langflow_client=None,
) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if (
            app.state.settings.enable_startup_ingest
            and app.state.ingestion_service is not None
        ):
            directory = Path(app.state.settings.examinations_dir)
            if directory.exists():
                app.state.ingestion_service.ingest_directory(directory)
        yield

    app = FastAPI(title="Clinical Graph RAG API", lifespan=lifespan)
    app.state.settings = settings

    if ingestion_service is None or query_pipeline is None or langflow_client is None:
        try:
            built = build_services(settings)
            ingestion_service = ingestion_service or built[0]
            query_pipeline = query_pipeline or built[1]
            langflow_client = langflow_client or built[2]
            app.state.postgres = built[3]
            app.state.qdrant = built[4]
            app.state.neo4j = built[5]
        except Exception as exc:
            app.state.startup_error = str(exc)
    app.state.ingestion_service = ingestion_service
    app.state.query_pipeline = query_pipeline
    app.state.langflow_client = langflow_client

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready")
    def ready() -> dict[str, Any]:
        checks = {}
        for name in ["postgres", "qdrant", "neo4j"]:
            service = getattr(app.state, name, None)
            if service is None or not hasattr(service, "health"):
                checks[name] = "not_configured"
                continue
            try:
                checks[name] = "ok" if service.health() else "failed"
            except Exception as exc:
                checks[name] = f"failed: {exc}"
        ready = all(value == "ok" for value in checks.values())
        return {"status": "ready" if ready else "not_ready", "checks": checks}

    @app.post("/api/v1/clinical-files/upload", status_code=202)
    async def upload_clinical_file(file: UploadFile = File(...)) -> dict[str, Any]:
        if settings.langflow_use_flow_for_ingest:
            if not settings.langflow_ingest_flow_id:
                raise HTTPException(
                    500,
                    "LANGFLOW_INGEST_FLOW_ID must be set when LANGFLOW_USE_FLOW_FOR_INGEST=true",
                )
            result = app.state.langflow_client.run_flow(
                settings.langflow_ingest_flow_id,
                {
                    "filename": file.filename,
                    "content": (await file.read()).decode("utf-8"),
                },
            )
            return {
                "status": "submitted",
                "flow_id": settings.langflow_ingest_flow_id,
                "result": result,
            }
        try:
            return app.state.ingestion_service.ingest_file(
                await file.read(), file.filename or "upload.json"
            )
        except Exception as exc:
            raise HTTPException(500, str(exc)) from exc

    @app.get("/api/v1/ingestion-runs/{ingestion_run_ref_code}")
    def ingestion_status(ingestion_run_ref_code: str) -> dict[str, Any]:
        run = app.state.ingestion_service.postgres.get_ingestion_run(
            ingestion_run_ref_code
        )
        if run is None:
            raise HTTPException(404, "ingestion run not found")
        return dict(run)

    @app.post("/api/v1/clinical-files/ingest-directory")
    def ingest_directory() -> dict[str, Any]:
        directory = Path(app.state.settings.examinations_dir)
        if not directory.exists():
            raise HTTPException(404, f"EXAMINATIONS_DIR does not exist: {directory}")
        return {"runs": app.state.ingestion_service.ingest_directory(directory)}

    @app.post("/api/v1/chat/query")
    def chat_query(payload: dict[str, Any]) -> dict[str, Any]:
        if settings.langflow_use_flow_for_chat:
            if not settings.langflow_chat_flow_id:
                raise HTTPException(
                    500,
                    "LANGFLOW_CHAT_FLOW_ID must be set when LANGFLOW_USE_FLOW_FOR_CHAT=true",
                )
            result = app.state.langflow_client.run_flow(
                settings.langflow_chat_flow_id, payload
            )
            return {
                "answer": result.get("answer", str(result)),
                "route_plan": result.get("route_plan", {}),
                "evidence": result.get("evidence", []),
                "memory_used": result.get("memory_used", []),
                "flow_id": settings.langflow_chat_flow_id,
            }
        try:
            return app.state.query_pipeline.answer(
                payload["query"],
                payload.get("patient_ref_code"),
                payload.get("session_ref_code"),
            )
        except Exception as exc:
            raise HTTPException(500, f"Query pipeline error: {str(exc)}") from exc

    @app.get("/api/v1/flows")
    def list_flows() -> dict[str, Any]:
        if app.state.langflow_client is None:
            return {"status": "not_configured", "flows": []}
        try:
            return {"status": "ok", "flows": app.state.langflow_client.list_flows()}
        except Exception as exc:
            return {"status": "unavailable", "error": str(exc), "flows": []}

    @app.get("/api/v1/flows/{flow_id}")
    def get_flow(flow_id: str) -> dict[str, Any]:
        try:
            return app.state.langflow_client.get_flow(flow_id)
        except Exception as exc:
            raise HTTPException(502, str(exc)) from exc

    @app.post("/api/v1/flows/{flow_id}/run")
    def run_flow(flow_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return app.state.langflow_client.run_flow(flow_id, payload)
        except Exception as exc:
            raise HTTPException(502, str(exc)) from exc

    return app


app = create_app()
