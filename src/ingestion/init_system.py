"""System initialization: PostgreSQL tables, Neo4j constraints, Qdrant collection.

Applies the canonical schema files from the ``schemas/`` directory so the
system is idempotent and can be re-run safely.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from langchain_openai import OpenAIEmbeddings

from config.clients import Neo4jClient, QdrantClient
from config.config import Settings, get_settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class InitPlan:
    postgres_schema_path: Path
    neo4j_schema_path: Path
    qdrant_collection: str
    qdrant_vector_size: int


def _repo_root(repo_root: Path | None = None) -> Path:
    """Resolve the repository root that contains the ``schemas/`` directory."""
    if repo_root is not None:
        return repo_root
    # src/ingestion/init_system.py -> parents[2] is the repo root.
    return Path(__file__).resolve().parents[2]


def initialize_system(
    settings: Settings | None = None, repo_root: Path | None = None
) -> InitPlan:
    """Initialize PostgreSQL, Neo4j, and Qdrant from schema files.

    1. Apply schemas/postgresql_schema.sql to PostgreSQL.
    2. Apply schemas/neo4j_schema.cypher constraints to Neo4j.
    3. Create the Qdrant collection with dense (cosine) + sparse vectors.
    4. Create payload indexes (handled by QdrantClient.ensure_collection).
    """
    settings = settings or get_settings()
    root = _repo_root(repo_root)
    postgres_schema_path = root / "schemas" / "postgresql_schema.sql"
    neo4j_schema_path = root / "schemas" / "neo4j_schema.cypher"

    # 1. PostgreSQL
    import psycopg

    with psycopg.connect(settings.postgres_dsn) as conn, conn.cursor() as cur:
        cur.execute(postgres_schema_path.read_text(encoding="utf-8"))

    # 2. Neo4j constraints
    neo4j = Neo4jClient(
        settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password
    )
    try:
        neo4j.apply_constraints(neo4j_schema_path.read_text(encoding="utf-8"))
    finally:
        neo4j.close()

    # 3 + 4. Qdrant collection + payload indexes
    # Detect the real embedding dimension when possible; fall back to the
    # configured dimension (1024 for BGE-m3) so init works offline.
    vector_size = settings.embedding_dimension
    try:
        embeddings = OpenAIEmbeddings(
            model=settings.embedding_model,
            base_url=settings.embedding_base_url,
            api_key=settings.embedding_api_key,
        )
        test_embedding = embeddings.embed_query("dimension probe")
        vector_size = len(test_embedding)
    except Exception as exc:
        logger.warning(
            "Could not detect embedding dimension, using configured %d: %s",
            vector_size,
            exc,
        )

    qdrant = QdrantClient(settings.qdrant_url, settings.qdrant_collection)

    force_recreate = os.environ.get("FORCE_RECREATE_COLLECTION", "false").lower() in (
        "true",
        "1",
        "yes",
    )
    if force_recreate and qdrant._client.collection_exists(
        settings.qdrant_collection
    ):
        logger.warning(
            "Forcing re-creation of Qdrant collection '%s' due to FORCE_RECREATE_COLLECTION=true",
            settings.qdrant_collection,
        )
        qdrant._client.delete_collection(settings.qdrant_collection)
    elif force_recreate:
        logger.info(
            "FORCE_RECREATE_COLLECTION=true but collection '%s' does not exist; creating it fresh.",
            settings.qdrant_collection,
        )

    qdrant.ensure_collection(vector_size)

    return InitPlan(
        postgres_schema_path=postgres_schema_path,
        neo4j_schema_path=neo4j_schema_path,
        qdrant_collection=settings.qdrant_collection,
        qdrant_vector_size=vector_size,
    )


def main() -> None:
    plan = initialize_system()
    print(
        f"Initialized: postgres={plan.postgres_schema_path} "
        f"neo4j={plan.neo4j_schema_path} "
        f"qdrant={plan.qdrant_collection} ({plan.qdrant_vector_size}-dim)"
    )


if __name__ == "__main__":
    main()
