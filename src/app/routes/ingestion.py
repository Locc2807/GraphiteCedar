"""POST /api/v1/files/upload, POST /api/v1/files/ingest-directory,
GET /api/v1/ingestion-runs/{ingestion_run_ref_code}."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import httpx
from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from config.config import Settings
from ingestion.service import IngestionService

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
            result = langflow.run(
                settings.langflow_ingest_flow_id,
                input_value=content_bytes.decode("utf-8", errors="replace"),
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


@router.get("/api/v1/ingestion-runs/{ingestion_run_ref_code}")
def ingestion_status(
    request: Request, ingestion_run_ref_code: str
) -> dict[str, Any]:
    run = request.app.state.postgres.get_ingestion_run(ingestion_run_ref_code)
    if run is None:
        raise HTTPException(404, "ingestion run not found")
    return dict(run)
