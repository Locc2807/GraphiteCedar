from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class InitPlan:
    postgres_schema_path: Path
    neo4j_constraints_path: Path
    qdrant_collection: str
    qdrant_vector_distance: str


def build_init_plan(repo_root: Path | None = None) -> InitPlan:
    root = repo_root or Path(__file__).resolve().parents[2]
    qdrant_schema = json.loads((root / "schemas" / "qdrant_collection_schema.json").read_text(encoding="utf-8"))
    return InitPlan(
        postgres_schema_path=root / "schemas" / "postgres_schema.sql",
        neo4j_constraints_path=root / "schemas" / "neo4j_constraints.cypher",
        qdrant_collection=qdrant_schema["collection_name"],
        qdrant_vector_distance=qdrant_schema["vectors"]["dense"]["distance"],
    )


def main() -> None:
    plan = build_init_plan()
    print(f"Init plan: postgres={plan.postgres_schema_path} neo4j={plan.neo4j_constraints_path} qdrant={plan.qdrant_collection}")


if __name__ == "__main__":
    main()
