"""GET /health and GET /ready endpoints."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request

router = APIRouter()


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/startup-error")
def startup_error(request: Request) -> dict[str, Any]:
    """Expose the most recent app-level startup error (if any).

    Returns 404 when there is no startup error (the normal case).
    """
    err = getattr(request.app.state, "startup_error", None)
    if err is None:
        raise HTTPException(404, "no startup error recorded")
    return {"error": err}


@router.get("/ready")
def ready(request: Request) -> dict[str, Any]:
    checks: dict[str, str] = {}
    details: dict[str, Any] = {}
    for name in ("postgres", "qdrant", "neo4j", "ingestion_service"):
        service = getattr(request.app.state, name, None)
        if service is None:
            checks[name] = "not_configured"
            continue
        if not hasattr(service, "health") and name != "ingestion_service":
            checks[name] = "no_health_method"
            continue
        try:
            if name == "ingestion_service":
                # IngestionService is tied to PostgresRepository — probe that.
                ok = service.postgres.health()
                checks[name] = "ok" if ok else "failed"
            else:
                ok = service.health()
                checks[name] = "ok" if ok else "failed"
        except Exception as exc:
            checks[name] = f"failed: {exc}"
    # Langflow SDK client health (idempotent, fast — GET /health on langflow)
    langflow = getattr(request.app.state, "langflow_client", None)
    if langflow is None:
        checks["langflow"] = "not_configured"
    else:
        try:
            checks["langflow"] = "ok" if langflow.health() else "failed"
        except Exception as exc:  # noqa: BLE001
            checks["langflow"] = f"failed: {exc}"

    startup_err = getattr(request.app.state, "startup_error", None)
    if startup_err:
        details["startup_error"] = startup_err

    status = "ready" if all(value == "ok" for value in checks.values()) else "not_ready"
    out: dict[str, Any] = {"status": status, "checks": checks}
    if details:
        out["details"] = details
    return out