"""POST /api/v1/clinical-files/upload, POST /api/v1/clinical-files/ingest-directory,
GET /api/v1/ingestion-runs/{ingestion_run_ref_code}."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from langflow_sdk import Client as LangflowClient

router = APIRouter()


@router.post("/api/v1/clinical-files/upload", status_code=202)
async def upload_clinical_file(request: Request, file: UploadFile = File(...)) -> dict[str, Any]:
    langflow_client: LangflowClient = request.app.state.langflow_client
    settings = request.app.state.settings
    if not settings.langflow_ingest_flow_id:
        raise HTTPException(
            500,
            "LANGFLOW_INGEST_FLOW_ID must be set",
        )
    try:
        content_bytes = await file.read()
        try:
            content_str = content_bytes.decode("utf-8")
        except UnicodeDecodeError:
            content_str = content_bytes.decode("latin1")
            
        result = langflow_client.run(
            settings.langflow_ingest_flow_id,
            input_value=file.filename or "upload.json",
            tweaks={
                "DocWriter": {
                    "file_data": content_str,
                }
            }
        )
        return {
            "status": "submitted",
            "flow_id": settings.langflow_ingest_flow_id,
            "session_id": result.session_id,
            "outputs": result.outputs,
        }
    except Exception as exc:
        raise HTTPException(502, f"Langflow ingest failed: {str(exc)}") from exc


@router.post("/api/v1/clinical-files/ingest-directory")
def ingest_directory(request: Request) -> dict[str, Any]:
    settings = request.app.state.settings
    directory = Path(settings.examinations_dir)
    if not directory.exists():
        raise HTTPException(404, f"EXAMINATIONS_DIR does not exist: {directory}")
    
    # We run the ingestion on every file in the directory using the Langflow flow
    langflow_client: LangflowClient = request.app.state.langflow_client
    if not settings.langflow_ingest_flow_id:
        raise HTTPException(500, "LANGFLOW_INGEST_FLOW_ID must be set")
        
    runs = []
    for filepath in directory.glob("*.json"):
        try:
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
            result = langflow_client.run(
                settings.langflow_ingest_flow_id,
                input_value=filepath.name,
                tweaks={
                    "DocWriter": {
                        "file_data": content,
                    }
                }
            )
            runs.append({
                "filename": filepath.name,
                "status": "success",
                "session_id": result.session_id,
            })
        except Exception as exc:
            runs.append({
                "filename": filepath.name,
                "status": "failed",
                "error": str(exc),
            })
            
    return {"runs": runs}


@router.get("/api/v1/ingestion-runs/{ingestion_run_ref_code}")
def ingestion_status(request: Request, ingestion_run_ref_code: str) -> dict[str, Any]:
    run = request.app.state.postgres.get_ingestion_run(
        ingestion_run_ref_code
    )
    if run is None:
        raise HTTPException(404, "ingestion run not found")
    return dict(run)