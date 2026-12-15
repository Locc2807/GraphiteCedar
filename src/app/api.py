"""FastAPI application factory.

Hosts:
  - /health, /ready                                 (liveness + per-backend readiness, includes Langflow)
  - /api/v1/chat/query                              (chat completion via Langflow chat flow)
  - /api/v1/files/...                               (file upload + directory ingest; routes between Langflow
                                                     and the in-process IngestionService depending on env)
  - /api/v1/flows/...                               (proxy to Langflow REST: list, get, run with full
                                                     options supported by POST /api/v1/run/<id>)

The ``langflow_sdk`` 0.2.x ``RunRequest`` model only exposes
{input_value, input_type, output_type, tweaks, stream}. Anything more advanced
(``output_component``, ``session_id``, the ``/run/advanced`` endpoint) needs to
be sent as the raw JSON body the Langflow REST endpoint accepts.

This module resolves that by owning ONE ``langflow_sdk.Client`` plus a thin
``LangflowService`` wrapper that:

  * builds the Langflow-backed JSON body for ANY flow-run combination,
  * exposes ``health()`` used by ``GET /ready``,
  * is closed cleanly during FastAPI shutdown.
"""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import httpx
from fastapi import Depends, FastAPI

from .routes import chat, flows, health, ingestion
from .security import require_api_key

from config.clients import (
    Embedder,
    Neo4jClient,
    QdrantClient,
)
from config.config import Settings, get_settings
from ingestion.postgres_repo import PostgresRepository
from ingestion.service import IngestionService

from langflow_sdk import Client as LangflowClient
from langflow_sdk.models import RunResponse


logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
#  LangflowService — owns the SDK client + fills the SDK's gaps
# --------------------------------------------------------------------------- #


@dataclass
class LangflowService:
    """Thin wrapper around official ``langflow_sdk.Client``.

    Why this exists:
      The SDK's ``RunRequest`` model only carries 5 fields. The Langflow REST
      endpoint at ``POST /api/v1/run/<id>`` accepts two more: ``session_id``
      and ``output_component``. ``Client.run_flow`` drops them on the floor.

    Public surface (stable):
      ``run(...)``           — accepts the FULL payload set Langflow accepts
                              (``input_value``, ``input_type``, ``output_type``,
                              ``output_component``, ``session_id``, ``tweaks``,
                              ``stream``) and POSTs to ``/api/v1/run/<id>``.
                              Returns ``RunResponse``.
      ``run_advanced(...)``  — POSTs to ``/api/v1/run/advanced/<id>`` so the
                              caller can name specific component outputs.
      ``run_simple(...)``    — convenience wrapper over ``Client.run`` for the
                              common "5-field" happy path.
      ``health()``           — synchronous liveness probe used by ``/ready``.
      ``close()``            — releases the underlying httpx connection pool.
    """

    client: LangflowClient
    base_url: str

    # ---- core ----------------------------------------------------------- #

    def run(
        self,
        flow_id: str,
        *,
        input_value: str = "",
        input_type: str = "chat",
        output_type: str = "chat",
        output_component: str = "",
        session_id: str = "",
        tweaks: dict[str, dict[str, Any]] | None = None,
        stream: bool = False,
    ) -> RunResponse:
        """Send a runtime call to ``POST /api/v1/run/<flow_id>``.

        Accepts every field the Langflow REST endpoint accepts (including the
        ones the SDK's ``RunRequest`` discards).
        """
        body: dict[str, Any] = {
            "input_value": input_value,
            "input_type": input_type,
            "output_type": output_type,
        }
        if output_component:
            body["output_component"] = output_component
        if session_id:
            body["session_id"] = session_id
        if tweaks:
            body["tweaks"] = tweaks
        if stream:
            body["stream"] = stream

        # Intentionally use the private httpx handle: the SDK's public Client.run
        # / run_flow helpers can't carry ``output_component`` / ``session_id``
        # because their Pydantic models exclude those fields.
        resp = self.client._http.post(  # noqa: SLF001
            f"/api/v1/run/{flow_id}",
            json=body,
        )
        resp.raise_for_status()
        # Reuse the SDK's response validator so callers get a RunResponse
        # object with helpers (first_text_output, get_chat_output, ...).
        return self.client._validate_model(  # noqa: SLF001
            RunResponse, resp.json()
        )

    def run_advanced(
        self,
        flow_id: str,
        *,
        inputs: list[dict[str, Any]] | None = None,
        outputs: list[str] | None = None,
        tweaks: dict[str, dict[str, Any]] | None = None,
        session_id: str = "",
        stream: bool = False,
    ) -> RunResponse:
        """Call ``POST /api/v1/run/advanced/<flow_id>`` for selective capture.

        The SDK has no helper for this endpoint; we hit it directly.
        """
        body: dict[str, Any] = {"stream": stream}
        if inputs:
            body["inputs"] = inputs
        if outputs:
            body["outputs"] = outputs
        if tweaks:
            body["tweaks"] = tweaks
        if session_id:
            body["session_id"] = session_id

        resp = self.client._http.post(  # noqa: SLF001
            f"/api/v1/run/advanced/{flow_id}",
            json=body,
        )
        resp.raise_for_status()
        return self.client._validate_model(  # noqa: SLF001
            RunResponse, resp.json()
        )

    def run_simple(
        self,
        flow_id: str,
        *,
        input_value: str = "",
        input_type: str = "chat",
        output_type: str = "chat",
        tweaks: dict[str, dict[str, Any]] | None = None,
    ) -> RunResponse:
        """Convenience wrapper over the SDK's ``Client.run`` for simple cases.

        Pro: keeps the SDK's typed happy path. Con: cannot pass
        ``output_component`` or ``session_id`` — call :meth:`run` directly.
        """
        return self.client.run(
            flow_id,
            input_value=input_value,
            input_type=input_type,
            output_type=output_type,
            tweaks=tweaks,
        )

    # ---- health & teardown --------------------------------------------- #

    def health(self) -> bool:
        """Sync liveness probe. ``GET /health`` on the Langflow server."""
        try:
            resp = self.client._http.get("/health")  # noqa: SLF001
            return 200 <= resp.status_code < 500
        except httpx.HTTPError as exc:
            logger.warning("Langflow health probe failed: %s", exc)
            return False

    def close(self) -> None:
        """Release the httpx connection pool (``LangflowClient.close``)."""
        try:
            self.client.close()
        except Exception:  # noqa: BLE001
            logger.exception("Error closing langflow SDK client")


# --------------------------------------------------------------------------- #
#  Service construction (split so startup doesn't take DB down)
# --------------------------------------------------------------------------- #


def _build_langflow(settings: Settings) -> LangflowService:
    """Construct the Langflow SDK client + service.

    Kept separate from DB client construction so a Langflow outage doesn't
    prevent startup of the SQL / ingestion paths.
    """
    client = LangflowClient(
        settings.langflow_url,
        api_key=settings.langflow_api_key,
        timeout=300.0,
    )
    return LangflowService(client=client, base_url=settings.langflow_url)


def _build_db_services(settings: Settings) -> tuple[
    PostgresRepository, QdrantClient, Neo4jClient
]:
    """Construct the three DB clients in the same order they were before."""
    return (
        PostgresRepository(settings.postgres_dsn),
        QdrantClient(settings.qdrant_url, settings.qdrant_collection),
        Neo4jClient(
            settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password
        ),
    )


def _build_ingestion_service(
    settings: Settings,
    postgres: PostgresRepository,
    qdrant: QdrantClient,
    neo4j: Neo4jClient,
) -> IngestionService:
    embedder = Embedder(
        settings.embedding_base_url,
        settings.embedding_model,
        api_key=settings.embedding_api_key,
        dimension=settings.embedding_dimension,
    )
    return IngestionService(
        postgres=postgres,
        embedder=embedder,
        qdrant=qdrant,
        neo4j=neo4j,
        llm=None,
        tenant_id=settings.tenant_id,
    )


def build_ingestion_service(settings: Settings) -> IngestionService:
    """Build an :class:`IngestionService` outside FastAPI (used by the CLI)."""
    postgres, qdrant, neo4j = _build_db_services(settings)
    return _build_ingestion_service(settings, postgres, qdrant, neo4j)


# --------------------------------------------------------------------------- #
#  FastAPI app + lifespan
# --------------------------------------------------------------------------- #


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise (and tear down) all heavy clients via startup/shutdown.

    Why this is better than ``create_app()`` doing it eagerly:
      * Imports no longer trigger network reads.
      * Stable startup ordering — Langflow client is constructed first so we
        can fail-fast with a precise error if the URL is malformed.
      * Tests using ``create_app(settings=..., langflow_client=...)`` can
        pre-construct the client and skip the lifespan altogether.
    """
    settings: Settings = app.state.settings
    try:
        langflow = _build_langflow(settings)
        db_services = _build_db_services(settings)
        postgres, qdrant, neo4j = db_services
        ingestion_service = _build_ingestion_service(
            settings, postgres, qdrant, neo4j,
        )
    except Exception as exc:  # noqa: BLE001
        # Capture for startup-error reporting; don't crash the process — some
        # clients can degrade gracefully. /ready will surface the problem.
        logger.exception("App startup failed")
        app.state.startup_error = str(exc)
    else:
        app.state.langflow_client = langflow
        app.state.postgres = postgres
        app.state.qdrant = qdrant
        app.state.neo4j = neo4j
        app.state.ingestion_service = ingestion_service
        app.state.startup_error = None

    try:
        yield
    finally:
        # Tear down clients we own (defensive so partial init works).
        langflow: LangflowService | None = getattr(
            app.state, "langflow_client", None
        )
        if langflow is not None:
            try:
                await asyncio.to_thread(langflow.close)
            except Exception:  # noqa: BLE001
                logger.exception("Langflow close failed during shutdown")
        neo4j_client = getattr(app.state, "neo4j", None)
        if neo4j_client is not None:
            try:
                await asyncio.to_thread(neo4j_client.close)
            except Exception:  # noqa: BLE001
                logger.exception("Neo4j close failed during shutdown")


def create_app(
    *,
    settings: Settings | None = None,
    langflow_client: LangflowService | LangflowClient | None = None,
) -> FastAPI:
    """Build the FastAPI app.

    Parameters
    ----------
    settings:
        Optional pre-built :class:`Settings`. Defaults to ``get_settings()``.
    langflow_client:
        Optional pre-built Langflow client (either wrapper, or raw SDK
        ``Client`` which will be wrapped in :class:`LangflowService`). When
        provided, the lifespan handler is skipped so unit tests can run
        without a real Langflow server.
    """
    settings = settings or get_settings()

    if langflow_client is not None:
        # Test path: build app with deps already constructed — skip lifespan.
        app = FastAPI(title="Healthcare Graph RAG API")
        app.state.settings = settings
        if isinstance(langflow_client, LangflowClient):
            app.state.langflow_client = LangflowService(
                client=langflow_client,
                base_url=settings.langflow_url,
            )
        else:
            app.state.langflow_client = langflow_client
        # DB + ingestion services are not auto-built in the test path.
    else:
        app = FastAPI(title="Healthcare Graph RAG API", lifespan=lifespan)
        app.state.settings = settings

    # Health probes stay open; everything that reads or writes clinical data,
    # or can run Langflow flows, requires an API key.
    protected = [Depends(require_api_key)]
    app.include_router(health.router)
    app.include_router(ingestion.router, dependencies=protected)
    app.include_router(chat.router, dependencies=protected)
    app.include_router(flows.router, dependencies=protected)
    return app


app = create_app()