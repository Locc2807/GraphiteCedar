"""POST /api/v1/clinical-files/upload, POST /api/v1/clinical-files/ingest-directory,
GET /api/v1/ingestion-runs/{ingestion_run_ref_code}."""
from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from langflow_sdk import Client as LangflowClient

from .ingestion_upload import upload_to_flow

logger = logging.getLogger(__name__)

router = APIRouter()

_READ_FILE_DISPLAY = "Read File"


@router.post("/api/v1/clinical-files/upload", status_code=202)
async def upload_clinical_file(
    request: Request, file: UploadFile = File(...)
) -> dict[str, Any]:
    langflow_client: LangflowClient = request.app.state.langflow_client
    settings = request.app.state.settings
    flow_id = settings.langflow_ingest_flow_id
    if not flow_id:
        raise HTTPException(
            500, "LANGFLOW_INGEST_FLOW_ID must be set"
        )

    try:
        # 1. Write uploaded bytes to a temp file
        content_bytes = await file.read()
        suffix = Path(file.filename or "upload.json").suffix or ".json"
        with tempfile.NamedTemporaryFile(
            suffix=suffix, delete=False
        ) as tmp:
            tmp.write(content_bytes)
            tmp_path = tmp.name

        try:
            # 2. Upload to Langflow so the built-in Read File component
            #    can consume it.  The return value is the tweaks dict.
            upload_tweaks = upload_to_flow(
                langflow_client,
                flow_id,
                tmp_path,
                file_component_id=_READ_FILE_DISPLAY,
            )

            # 3. Run the flow — the tweak sets the Read File's path.
            result = langflow_client.run(
                flow_id,
                input_value=file.filename or "upload.json",
                tweaks=upload_tweaks,
            )
            return {
                "status": "submitted",
                "flow_id": flow_id,
                "session_id": result.session_id,
                "outputs": result.outputs,
            }

        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    except Exception as exc:
        raise HTTPException(502, f"Langflow ingest failed: {str(exc)}") from exc


@router.post("/api/v1/clinical-files/ingest-directory")
async def ingest_directory(request: Request) -> dict[str, Any]:
    settings = request.app.state.settings
    directory = Path(settings.examinations_dir)
    if not directory.exists():
        raise HTTPException(404, f"EXAMINATIONS_DIR does not exist: {directory}")

    langflow_client: LangflowClient = request.app.state.langflow_client
    flow_id = settings.langflow_ingest_flow_id
    if not flow_id:
        raise HTTPException(500, "LANGFLOW_INGEST_FLOW_ID must be set")

    runs: list[dict[str, Any]] = []
    for filepath in sorted(directory.glob("*.json")):
        try:
            # 1. Upload each file to Langflow
            upload_tweaks = upload_to_flow(
                langflow_client,
                flow_id,
                filepath,
                file_component_id=_READ_FILE_DISPLAY,
            )

            # 2. Run the flow with the uploaded file path
            result = langflow_client.run(
                flow_id,
                input_value=filepath.name,
                tweaks=upload_tweaks,
            )
            runs.append({
                "filename": filepath.name,
                "status": "success",
                "session_id": result.session_id,
            })
        except Exception as exc:
            logger.warning("ingest-directory failed for %s: %s", filepath.name, exc)
            runs.append({
                "filename": filepath.name,
                "status": "failed",
                "error": str(exc),
            })

    return {"runs": runs}


@router.get("/api/v1/ingestion-runs/{ingestion_run_ref_code}")
def ingestion_status(
    request: Request, ingestion_run_ref_code: str
) -> dict[str, Any]:
    run = request.app.state.postgres.get_ingestion_run(ingestion_run_ref_code)
    if run is None:
        raise HTTPException(404, "ingestion run not found")
    return dict(run)
