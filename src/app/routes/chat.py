"""POST /api/v1/chat/query endpoint."""
from __future__ import annotations

import httpx
from typing import Any

from fastapi import APIRouter, HTTPException, Request


router = APIRouter()


@router.post("/api/v1/chat/query")
def chat_query(request: Request, payload: dict[str, Any]) -> dict[str, Any]:
    langflow = getattr(requeswt.app.state, "langflow_client", None)
    settings = request.app.state.settings
    if not settings.langflow_chat_flow_id:
        raise HTTPException(
            500,
            "LANGFLOW_CHAT_FLOW_ID must be set",
        )
    if langflow is None:
        raise HTTPException(503, "Langflow service unavailable")

    patient_ref_code = payload.get("patient_ref_code", "")
    session_id = payload.get("session_id", "")
    query = payload.get("query", "")

    # Per AGENTS.md, downstream retrievers use 'patient_scope'
    # from the analyzer; we only tweak the analyzer itself.
    tweaks = {}
    if patient_ref_code:
        tweaks["Clinical Query Analyzer"] = {"patient_ref_code": patient_ref_code}

    try:
        result = langflow.run(
            settings.langflow_chat_flow_id,
            input_value=query,
            session_id=session_id,
            tweaks=tweaks,
        )
        answer = result.first_text_output() or str(result.outputs)
        return {
            "answer": answer,
            "session_id": result.session_id,
            "flow_id": settings.langflow_chat_flow_id,
        }
    except httpx.HTTPStatusError as exc:
        raise HTTPException(502, f"Langflow API error: HTTP {exc.response.status_code}") from exc
    except httpx.RequestError as exc:
        raise HTTPException(503, f"Langflow unreachable: {str(exc)}") from exc
    except Exception as exc:
        raise HTTPException(500, f"Langflow run failed: {str(exc)}") from exc
