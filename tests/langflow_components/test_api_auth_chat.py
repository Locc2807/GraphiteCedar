"""API-key auth and request validation for the public routes."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from app.security import key_is_valid
from config.config import Settings

KEY = "test-key-123"
HEADERS = {"X-API-Key": KEY}


def _client(**settings_overrides) -> tuple[TestClient, MagicMock]:
    settings = Settings(langflow_chat_flow_id="flow-1", **settings_overrides)
    langflow = MagicMock()
    langflow.run.return_value = SimpleNamespace(
        first_text_output=lambda: "câu trả lời",
        session_id="s1",
        outputs=[],
    )
    return TestClient(create_app(settings=settings, langflow_client=langflow)), langflow


def test_key_is_valid():
    assert key_is_valid("a", ("a", "b"))
    assert key_is_valid("b", ("a", "b"))
    assert not key_is_valid("c", ("a", "b"))
    assert not key_is_valid("", ("a",))
    assert not key_is_valid(None, ("a",))
    assert not key_is_valid("a", ())


def test_chat_requires_api_key():
    client, langflow = _client(api_keys=(KEY,))

    assert client.post("/api/v1/chat/query", json={"query": "hi"}).status_code == 401
    bad = client.post("/api/v1/chat/query", json={"query": "hi"}, headers={"X-API-Key": "nope"})
    assert bad.status_code == 401
    langflow.run.assert_not_called()


def test_chat_with_valid_key_runs_flow_scoped_to_patient():
    client, langflow = _client(api_keys=(KEY,))

    resp = client.post(
        "/api/v1/chat/query",
        json={"query": "  Tóm tắt bệnh gan  ", "patient_ref_code": "DR180001474", "session_id": ""},
        headers=HEADERS,
    )

    assert resp.status_code == 200
    assert resp.json() == {"answer": "câu trả lời", "session_id": "s1", "flow_id": "flow-1"}
    kwargs = langflow.run.call_args.kwargs
    assert kwargs["input_value"] == "Tóm tắt bệnh gan"
    assert kwargs["tweaks"] == {"Clinical Query Analyzer": {"patient_ref_code": "DR180001474"}}
    assert kwargs["session_id"] == ""


def test_no_configured_keys_fails_closed():
    client, langflow = _client()

    resp = client.post("/api/v1/chat/query", json={"query": "hi"}, headers=HEADERS)

    assert resp.status_code == 503
    langflow.run.assert_not_called()


def test_auth_can_be_disabled_explicitly():
    client, _ = _client(api_auth_disabled=True)

    assert client.post("/api/v1/chat/query", json={"query": "hi"}).status_code == 200


@pytest.mark.parametrize(
    "path,method",
    [
        ("/api/v1/flows", "get"),
        ("/api/v1/flows/abc", "get"),
        ("/api/v1/flows/abc/run", "post"),
        ("/api/v1/flows/abc/advanced-run", "post"),
        ("/api/v1/files/ingest-directory", "post"),
        ("/api/v1/ingestion-runs/x", "get"),
    ],
)
def test_other_data_routes_are_protected(path, method):
    client, _ = _client(api_keys=(KEY,))

    resp = getattr(client, method)(path, **({"json": {}} if method == "post" else {}))

    assert resp.status_code == 401


def test_health_stays_open():
    client, _ = _client(api_keys=(KEY,))

    assert client.get("/health").status_code == 200


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"query": ""},
        {"query": "   "},
        {"query": "x" * 4001},
        {"query": "hi", "patient_ref_code": "P1' OR '1'='1"},
        {"query": "hi", "patient_ref_code": "../../etc"},
        {"query": "hi", "patient_ref_code": "A" * 65},
        {"query": "hi", "session_id": "bad session!"},
        {"query": 123},
    ],
)
def test_chat_rejects_invalid_payload(body):
    client, langflow = _client(api_keys=(KEY,))

    resp = client.post("/api/v1/chat/query", json=body, headers=HEADERS)

    assert resp.status_code == 422
    langflow.run.assert_not_called()


def test_chat_does_not_leak_internal_errors():
    client, langflow = _client(api_keys=(KEY,))
    langflow.run.side_effect = RuntimeError("secret-host.internal:7860 refused")

    resp = client.post("/api/v1/chat/query", json={"query": "hi"}, headers=HEADERS)

    assert resp.status_code == 500
    assert "secret-host" not in resp.text
