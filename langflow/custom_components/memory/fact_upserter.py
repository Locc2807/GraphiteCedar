from __future__ import annotations

from clinical_rag.clients import Neo4jClient
from clinical_rag.config import get_settings
from clinical_rag.postgres_repo import PostgresRepository

try:
    from langflow.custom import Component
    from langflow.io import DataInput, Output
except Exception:
    Component = object

    class _Stub:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    DataInput = _Stub
    Output = _Stub


class FactNodeUpserter(Component):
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
