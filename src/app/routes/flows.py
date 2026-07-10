"""GET /api/v1/flows, GET /api/v1/flows/{flow_id},
POST /api/v1/flows/{flow_id}/run — proxy to Langflow REST API.

We use our :class:`LangflowService` so we can carry the full payload the
Langflow endpoint accepts (``output_component``, ``session_id`` etc.) instead
of being limited by the SDK's stripped ``RunRequest`` model.
"""
from __future__ import annotations

import httpx
from typing import Any

from fastapi import APIRouter, HTTPException, Request


router = APIRouter()


def _service(request: Request):
    langflow = getattr(request.app.state, "langflow_client", None)
    if langflow is None:
        raise HTTPException(503, "Langflow service unavailable")
    return langflow


@router.get("/api/v1/flows")
def list_flows(request: Request) -> dict[str, Any]:
    settings = request.app.state.settings
    try:
        langflow = _service(request)
    except HTTPException:
        return {"status": "not_configured", "flows": []}
    try:
        # ``get_all=True`` works around an SDK 0.2.x pagination quirk where the
        # server returns a dict response instead of a flat list for short pages
        # when ``get_all=False``.
        flows = [f.model_dump(mode="json") for f in langflow.client.list_flows(get_all=True)]
        return {"status": "ok", "flows": flows}
    except Exception as exc:  # noqa: BLE001
        return {"status": "unavailable", "error": str(exc), "flows": []}


@router.get("/api/v1/flows/{flow_id}")
def get_flow(request: Request, flow_id: str) -> dict[str, Any]:
    langflow = _service(request)
    try:
        flow = langflow.client.get_flow(flow_id)
        return flow.model_dump(mode="json")
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(502, str(exc)) from exc


@router.post("/api/v1/flows/{flow_id}/run")
def run_flow(request: Request, flow_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Forward to ``POST /api/v1/run/<flow_id>`` with the full body shape.

    Body fields (all optional, matching Langflow's REST):
        input_value       (str)
        input_type        (str = "chat")
        output_type       (str = "chat")
        output_component  (str)   <-- SDK RunRequest can't represent this
        session_id        (str)   <-- ditto
        tweaks            (dict)
        stream            (bool)
    """
    langflow = _service(request)
    try:
        result = langflow.run(
            flow_id,
            input_value=payload.get("input_value", ""),
            input_type=payload.get("input_type", "chat"),
            output_type=payload.get("output_type", "chat"),
            output_component=payload.get("output_component", ""),
            session_id=payload.get("session_id", ""),
            tweaks=payload.get("tweaks"),
            stream=payload.get("stream", False),
        )
        return result.model_dump(mode="json")
    except httpx.HTTPStatusError as exc:
        raise HTTPException(502, f"Langflow API error: HTTP {exc.response.status_code}") from exc
    except httpx.RequestError as exc:
        raise HTTPException(503, f"Langflow unreachable: {str(exc)}") from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, str(exc)) from exc


@router.post("/api/v1/flows/{flow_id}/advanced-run")
def run_flow_advanced(request: Request, flow_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Forward to ``POST /api/v1/run/advanced/<flow_id>``.

    Lets the caller pick specific component outputs.
    """
    langflow = _service(request)
    try:
        result = langflow.run_advanced(
            flow_id,
            inputs=payload.get("inputs"),
            outputs=payload.get("outputs"),
            tweaks=payload.get("tweaks"),
            session_id=payload.get("session_id", ""),
            stream=payload.get("stream", False),
        )
        return result.model_dump(mode="json")
    except httpx.HTTPStatusError as exc:
        raise HTTPException(502, f"Langflow API error: HTTP {exc.response.status_code}") from exc
    except httpx.RequestError as exc:
        raise HTTPException(503, f"Langflow unreachable: {str(exc)}") from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, str(exc)) from exc