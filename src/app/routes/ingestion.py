"""POST /api/v1/files/upload, POST /api/v1/files/ingest-directory,
GET /api/v1/ingestion-runs/{ingestion_run_ref_code}."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import httpx
from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from config.config import Settings
from ingestion.decoding import UploadDecodeError, decode_upload_text
from ingestion.service import RUN_STATUSES, IngestionService

logger = logging.getLogger(__name__)

router = APIRouter()


def _get_service(request: Request) -> IngestionService:
    service = getattr(request.app.state, "ingestion_service", None)
    if service is None:
        raise HTTPException(503, "ingestion service unavailable")
    return service


def _get_langflow(request: Request):
    langflow = getattr(request.app.state, "langflow_client", None)
    if langflow is None:
        raise HTTPException(503, "Langflow service unavailable")
    return langflow


@router.post("/api/v1/files/upload", status_code=202)
async def upload_file(
    request: Request, file: UploadFile = File(...)
) -> dict[str, Any]:
    settings: Settings = request.app.state.settings

    try:
        content_bytes = await file.read()
    except Exception as exc:
        raise HTTPException(400, f"Failed to read file: {str(exc)}") from exc

    if settings.langflow_use_flow_for_ingest and settings.langflow_ingest_flow_id:
        langflow = _get_langflow(request)
        # Always pass bytes as a UTF-8 string fallback — the ingest flow
        # typically has a ChatInput node wired to a parser; for binary/file
        # ingestion, prefer the in-process IngestionService path.
        try:
            input_text = decode_upload_text(content_bytes, file.filename or "upload")
        except UploadDecodeError as exc:
            raise HTTPException(400, str(exc)) from exc
        try:
            result = langflow.run(
                settings.langflow_ingest_flow_id,
                input_value=input_text,
                tweaks={},
            )
            return result.model_dump(mode="json")
        except httpx.HTTPStatusError as exc:
            raise HTTPException(
                502,
                f"Langflow ingest API error: HTTP {exc.response.status_code}",
            ) from exc
        except httpx.RequestError as exc:
            raise HTTPException(503, f"Langflow unreachable: {str(exc)}") from exc

    # Fallback: Python-direct ingestion
    service = _get_service(request)
    try:
        result = service.ingest_file(
            content_bytes, file.filename or "upload.json"
        )
        return result
    except Exception as exc:
        raise HTTPException(502, f"Ingestion failed: {str(exc)}") from exc


@router.post("/api/v1/files/ingest-directory")
async def ingest_directory(request: Request) -> dict[str, Any]:
    service = _get_service(request)
    settings = request.app.state.settings
    directory = Path(settings.examinations_dir)
    if not directory.exists():
        raise HTTPException(404, f"EXAMINATIONS_DIR does not exist: {directory}")

    runs = service.ingest_directory(directory)
    return {"runs": runs}


@router.get("/api/v1/ingestion-runs")
def list_runs(
    request: Request, status: str | None = None, limit: int = 50
) -> dict[str, Any]:
    """List runs; ``status`` is comma separated (e.g. ``partial,failed``)."""
    statuses: tuple[str, ...] | None = None
    if status:
        statuses = tuple(s.strip() for s in status.split(",") if s.strip())
        bad = [s for s in statuses if s not in RUN_STATUSES]
        if bad:
            raise HTTPException(422, f"unknown status: {', '.join(bad)}")
    if not 1 <= limit <= 500:
        raise HTTPException(422, "limit must be between 1 and 500")
    runs = request.app.state.postgres.list_ingestion_runs(statuses, limit)
    return {"runs": [dict(r) for r in runs]}


@router.post("/api/v1/ingestion-runs/{ingestion_run_ref_code}/reconcile")
def reconcile_run(
    request: Request, ingestion_run_ref_code: str
) -> dict[str, Any]:
    """Retry the Neo4j/Qdrant/entity steps of a partial or failed run."""
    service = _get_service(request)
    try:
        return service.reconcile_run(ingestion_run_ref_code)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.get("/api/v1/ingestion-runs/{ingestion_run_ref_code}")
def ingestion_status(
    request: Request, ingestion_run_ref_code: str
) -> dict[str, Any]:
    run = request.app.state.postgres.get_ingestion_run(ingestion_run_ref_code)
    if run is None:
        raise HTTPException(404, "ingestion run not found")
    return dict(run)
