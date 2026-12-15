"""API-key authentication for the public routes.

Clients send ``X-API-Key: <key>``; valid keys come from ``API_KEYS``.
Fail closed: with no keys configured the routes answer 503 instead of being
open, unless ``API_AUTH_DISABLED=true`` is set explicitly (local dev only).
"""
from __future__ import annotations

import hmac

from fastapi import HTTPException, Request, Security
from fastapi.security import APIKeyHeader

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def key_is_valid(provided: str | None, allowed: tuple[str, ...]) -> bool:
    """Constant-time check of ``provided`` against every allowed key."""
    if not provided:
        return False
    provided_bytes = provided.encode("utf-8")
    matched = False
    for key in allowed:  # no early exit: keep timing independent of the match
        matched |= hmac.compare_digest(provided_bytes, key.encode("utf-8"))
    return matched


def require_api_key(
    request: Request,
    provided: str | None = Security(_api_key_header),
) -> None:
    """FastAPI dependency: reject requests without a valid API key."""
    settings = request.app.state.settings
    if settings.api_auth_disabled:
        return
    if not settings.api_keys:
        raise HTTPException(503, "API authentication is not configured (set API_KEYS)")
    if not key_is_valid(provided, settings.api_keys):
        raise HTTPException(
            401,
            "Invalid or missing API key",
            headers={"WWW-Authenticate": "ApiKey"},
        )
