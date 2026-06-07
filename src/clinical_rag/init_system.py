from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .clients import Neo4jClient, OpenAIEmbeddingClient, QdrantClient
from .config import Settings, get_settings


@dataclass(frozen=True)
class InitPlan:
    postgres_schema_path: Path
    neo4j_constraints_path: Path
    qdrant_collection: str
    qdrant_vector_distance: str


def build_init_plan(repo_root: Path | None = None) -> InitPlan:
    root = repo_root or Path(__file__).resolve().parents[2]
    qdrant_schema = json.loads(
        (root / "schemas" / "qdrant_collection_schema.json").read_text(encoding="utf-8")
    )
    return InitPlan(
        postgres_schema_path=root / "schemas" / "postgres_schema.sql",
        neo4j_constraints_path=root / "schemas" / "neo4j_constraints.cypher",
        qdrant_collection=qdrant_schema["collection_name"],
        qdrant_vector_distance=qdrant_schema["vectors"]["dense"]["distance"],
    )


def initialize_system(
    settings: Settings | None = None, repo_root: Path | None = None
) -> InitPlan:
    settings = settings or get_settings()
    root = repo_root or Path(__file__).resolve().parents[2]
    plan = build_init_plan(root)

    import psycopg

    with psycopg.connect(settings.postgres_dsn) as conn, conn.cursor() as cur:
        cur.execute(plan.postgres_schema_path.read_text(encoding="utf-8"))

    neo4j = Neo4jClient(
        settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password
    )
    try:
        neo4j.apply_constraints(plan.neo4j_constraints_path.read_text(encoding="utf-8"))
    finally:
        neo4j.close()

    embedder = OpenAIEmbeddingClient(
        settings.embedding_base_url,
        settings.embedding_api_key,
        settings.embedding_model,
    )
    qdrant = QdrantClient(settings.qdrant_url, settings.qdrant_collection)
    try:
        vector_size = embedder.detect_dimension()
    except Exception:
        # Fallback: infer from model name or default to 768 for BGE-M3
        if "bge-m3" in settings.embedding_model.lower():
            vector_size = 768
        else:
            raise
    qdrant.ensure_collection(vector_size)
    return plan


def main() -> None:
    plan = initialize_system()
    print(
        f"Initialized: postgres={plan.postgres_schema_path} neo4j={plan.neo4j_constraints_path} qdrant={plan.qdrant_collection}"
    )


if __name__ == "__main__":
    main()
