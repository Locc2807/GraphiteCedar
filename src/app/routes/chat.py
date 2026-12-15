"""POST /api/v1/chat/query endpoint."""
from __future__ import annotations

import logging
from typing import Annotated

import httpx
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator

logger = logging.getLogger(__name__)

router = APIRouter()

# Patient codes look like DR180001474 / PAT-001: no spaces, quotes or operators.
_REF_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}$"
_SESSION_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$"


class ChatQueryRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    query: Annotated[str, Field(min_length=1, max_length=4000)]
    patient_ref_code: Annotated[str, Field(pattern=_REF_PATTERN)] | None = None
    session_id: Annotated[str, Field(pattern=_SESSION_PATTERN)] | None = None

    @field_validator("patient_ref_code", "session_id", mode="before")
    @classmethod
    def _blank_to_none(cls, value):
        """Existing clients send "" for 'not provided'."""
        if isinstance(value, str) and not value.strip():
            return None
        return value


class ChatQueryResponse(BaseModel):
    answer: str
    session_id: str | None = None
    flow_id: str


@router.post("/api/v1/chat/query", response_model=ChatQueryResponse)
def chat_query(request: Request, payload: ChatQueryRequest) -> ChatQueryResponse:
    langflow = getattr(request.app.state, "langflow_client", None)
    settings = request.app.state.settings
    if not settings.langflow_chat_flow_id:
        raise HTTPException(500, "LANGFLOW_CHAT_FLOW_ID must be set")
    if langflow is None:
        raise HTTPException(503, "Langflow service unavailable")

    # Per AGENTS.md, downstream retrievers use 'patient_scope'
    # from the analyzer; we only tweak the analyzer itself.
    tweaks = {}
    if payload.patient_ref_code:
        tweaks["Clinical Query Analyzer"] = {"patient_ref_code": payload.patient_ref_code}

    try:
        result = langflow.run(
            settings.langflow_chat_flow_id,
            input_value=payload.query,
            session_id=payload.session_id or "",
            tweaks=tweaks,
        )
    except httpx.HTTPStatusError as exc:
        logger.warning("Langflow returned HTTP %s", exc.response.status_code)
        raise HTTPException(502, f"Langflow API error: HTTP {exc.response.status_code}") from exc
    except httpx.RequestError as exc:
        logger.warning("Langflow unreachable: %s", exc)
        raise HTTPException(503, "Langflow unreachable") from exc
    except Exception as exc:
        # Do not leak internal details (hosts, stack hints) to the caller.
        logger.exception("Langflow run failed")
        raise HTTPException(500, "Chat request failed") from exc

    return ChatQueryResponse(
        answer=result.first_text_output() or str(result.outputs),
        session_id=result.session_id,
        flow_id=settings.langflow_chat_flow_id,
    )
