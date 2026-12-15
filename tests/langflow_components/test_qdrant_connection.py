"""Every Qdrant consumer must resolve its endpoint from QDRANT_URL."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from config.clients import resolve_qdrant_url

ROOT = Path(__file__).resolve().parents[2]


def test_empty_host_uses_qdrant_url(monkeypatch):
    monkeypatch.setenv("QDRANT_URL", "http://q.example:7000")
    assert resolve_qdrant_url("", "") == "http://q.example:7000"
    assert resolve_qdrant_url(None, None) == "http://q.example:7000"


def test_explicit_host_overrides_url(monkeypatch):
    monkeypatch.setenv("QDRANT_URL", "http://q.example:7000")
    assert resolve_qdrant_url("other", "6444") == "http://other:6444"
    assert resolve_qdrant_url("other", "") == "http://other:6333"


def test_hybrid_client_is_http_by_default_and_grpc_opt_in(monkeypatch):
    from query_components.hybrid_qdrant_search import HybridQdrantSearch

    for flag, expected in (("", False), ("true", True)):
        monkeypatch.setenv("QDRANT_PREFER_GRPC", flag or "false")
        HybridQdrantSearch._qclient = None
        with patch("qdrant_client.QdrantClient", return_value=MagicMock()) as cls:
            HybridQdrantSearch._get_qdrant_client("http://qdrant:6333")
        cls.assert_called_once_with(url="http://qdrant:6333", prefer_grpc=expected)
    HybridQdrantSearch._qclient = None


def test_compose_qdrant_has_real_healthcheck():
    text = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert '"NONE"' not in text
    assert "/dev/tcp/127.0.0.1/6333" in text
