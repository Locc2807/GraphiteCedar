"""POST /api/v1/chat/query endpoint."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request

from langflow_sdk import Client as LangflowClient

router = APIRouter()


@router.post("/api/v1/chat/query")
def chat_query(request: Request, payload: dict[str, Any]) -> dict[str, Any]:
    langflow_client: LangflowClient = request.app.state.langflow_client
    settings = request.app.state.settings
    if not settings.langflow_chat_flow_id:
        raise HTTPException(
            500,
            "LANGFLOW_CHAT_FLOW_ID must be set",
        )
    try:
        patient_ref_code = payload.get("patient_ref_code", "")
        result = langflow_client.run(
            settings.langflow_chat_flow_id,
            input_value=payload.get("query", ""),
            tweaks={
                "Clinical Query Analyzer": {"patient_ref_code": patient_ref_code},
                "Vector Retriever": {"patient_ref_code": patient_ref_code},
                "SQL Retriever": {"patient_ref_code": patient_ref_code},
                "Graph Retriever": {"patient_ref_code": patient_ref_code},
                "Memory Manager": {"patient_ref_code": patient_ref_code},
            },
        )
        answer = result.first_text_output() or str(result.outputs)
        return {
            "answer": answer,
            "session_id": result.session_id,
            "flow_id": settings.langflow_chat_flow_id,
        }
    except Exception as exc:
        raise HTTPException(502, f"Langflow run failed: {str(exc)}") from exc