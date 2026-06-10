"""GET /health and GET /ready endpoints."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request

router = APIRouter()


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}

@router.get("/ready")
def ready(request: Request) -> dict[str, Any]:
    checks: dict[str, str] = {}
    for name in ["postgres", "qdrant", "neo4j"]:
        service = getattr(request.app.state, name, None)
        if service is None or not hasattr(service, "health"):
            checks[name] = "not_configured"
            continue
        try:
            checks[name] = "ok" if service.health() else "failed"
        except Exception as exc:
            checks[name] = f"failed: {exc}"
    status = "ready" if all(value == "ok" for value in checks.values()) else "not_ready"
    return {"status": status, "checks": checks}