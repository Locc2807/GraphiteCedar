from __future__ import annotations

import json
from pathlib import Path

import yaml

from clinical_rag.init_system import build_init_plan


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_docker_compose_declares_required_services_and_env_driven_config():
    compose = yaml.safe_load(
        (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    )
    services = compose["services"]

    assert {"api", "postgres", "qdrant", "neo4j", "langflow"}.issubset(services)
    assert services["api"]["env_file"][0]["path"] == ".env"
    assert services["api"]["env_file"][0]["required"] is False
    assert (
        services["api"]["environment"]["QDRANT_COLLECTION"]
        == "${QDRANT_COLLECTION:-clinical_chunks}"
    )
    assert "host.docker.internal:host-gateway" in services["api"]["extra_hosts"]
    assert (
        services["langflow"]["environment"]["LANGFLOW_COMPONENTS_PATH"]
        == "/app/custom_components"
    )


def test_init_plan_uses_schema_files_and_clinical_chunks_collection():
    plan = build_init_plan(REPO_ROOT)

    assert plan.postgres_schema_path.name == "postgres_schema.sql"
    assert plan.neo4j_constraints_path.name == "neo4j_constraints.cypher"
    assert plan.qdrant_collection == "clinical_chunks"
    assert plan.qdrant_vector_distance == "Cosine"
