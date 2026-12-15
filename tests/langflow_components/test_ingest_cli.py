"""The ingest-directory CLI must be importable and wire the real service."""
from __future__ import annotations

from unittest.mock import MagicMock

import app.api as api
from config.config import Settings


def test_cli_imports_build_ingestion_service():
    import ingestion.ingest_directory as cli

    assert cli.build_ingestion_service is api.build_ingestion_service


def test_build_ingestion_service_wires_db_clients(monkeypatch):
    postgres, qdrant, neo4j = object(), object(), object()
    service = MagicMock()
    build = MagicMock(return_value=service)
    monkeypatch.setattr(api, "_build_db_services", lambda s: (postgres, qdrant, neo4j))
    monkeypatch.setattr(api, "_build_ingestion_service", build)
    settings = Settings()

    assert api.build_ingestion_service(settings) is service
    build.assert_called_once_with(settings, postgres, qdrant, neo4j)
