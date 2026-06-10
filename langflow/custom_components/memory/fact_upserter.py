from __future__ import annotations

from clinical_rag.clients import Neo4jClient
from clinical_rag.config import get_settings
from clinical_rag.postgres_repo import PostgresRepository

try:
    from ..base import DataInput, Output, ThinComponent
except ImportError:
    from base import DataInput, Output, ThinComponent


class FactNodeUpserter(ThinComponent):
    display_name = "Fact Node Upserter"
    name = "FactNodeUpserter"
    description = (
        "Validate, dedupe, upsert PostgreSQL patient_facts and Neo4j FactNode."
    )
    icon = "save"
    category = "Clinical RAG / Memory"
    inputs = [
        DataInput(
            name="fact_candidates",
            display_name="Fact Candidates",
            info="List of fact candidates to upsert.",
        ),
    ]
    outputs = [
        Output(
            display_name="Fact Upsert Report", name="fact_upsert_report", method="run"
        )
    ]

    def run(self, fact_candidates):
        settings = get_settings()
        repo = PostgresRepository(settings.postgres_dsn)
        neo4j_client = Neo4jClient(
            settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password
        )
        repo.upsert_patient_facts(fact_candidates)
        neo4j_client.upsert_fact_nodes(fact_candidates)
        return {"facts_upserted": len(fact_candidates)}
