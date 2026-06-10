"""GET /api/v1/flows, GET /api/v1/flows/{flow_id}, POST /api/v1/flows/{flow_id}/run."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request

from langflow_sdk import Client as LangflowClient
from langflow_sdk.models import RunRequest

router = APIRouter()


@router.get("/api/v1/flows")
def list_flows(request: Request) -> dict[str, Any]:
    langflow_client: LangflowClient = request.app.state.langflow_client
    if langflow_client is None:
        return {"status": "not_configured", "flows": []}
    try:
        # get_all=True to work around SDK 0.2.0 pagination bug (server returns dict with items)
        flows = [f.model_dump(mode="json") for f in langflow_client.list_flows(get_all=True)]
        return {
            "status": "ok",
            "flows": flows,
        }
    except Exception as exc:
        return {"status": "unavailable", "error": str(exc), "flows": []}


@router.get("/api/v1/flows/{flow_id}")
def get_flow(request: Request, flow_id: str) -> dict[str, Any]:
    langflow_client: LangflowClient = request.app.state.langflow_client
    try:
        flow = langflow_client.get_flow(flow_id)
        return flow.model_dump(mode="json")
    except Exception as exc:
        raise HTTPException(502, str(exc)) from exc


@router.post("/api/v1/flows/{flow_id}/run")
def run_flow(request: Request, flow_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    langflow_client: LangflowClient = request.app.state.langflow_client
    try:
        # Build RunRequest directly from payload dict
        req = RunRequest(
            input_value=payload.get("input_value", ""),
            input_type=payload.get("input_type", "chat"),
            output_type=payload.get("output_type", "chat"),
            tweaks=payload.get("tweaks"),
            stream=payload.get("stream", False),
        )
        result = langflow_client.run_flow(flow_id, req)
        return result.model_dump(mode="json")
    except Exception as exc:
        raise HTTPException(502, str(exc)) from exc