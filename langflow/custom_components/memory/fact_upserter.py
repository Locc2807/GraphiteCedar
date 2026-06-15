from __future__ import annotations

try:
    from clinical_rag.clients import Neo4jClient
    from clinical_rag.config import get_settings
    from clinical_rag.postgres_repo import PostgresRepository

    _HAS_CLINICAL_RAG = True
except Exception:
    _HAS_CLINICAL_RAG = False

try:
    from lfx.custom import Component
    from lfx.io import DataInput, Output
except Exception:
    Component = object

    class _Stub:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    DataInput = _Stub
    Output = _Stub


def _unwrap(value):
    if hasattr(value, "data") and isinstance(value.data, dict):
        if "value" in value.data:
            return value.data["value"]
    return value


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

    def run(self):
        if not _HAS_CLINICAL_RAG:
            msg = "clinical_rag package not available"
            raise ImportError(msg)
        fact_candidates = _unwrap(self.fact_candidates)
        settings = get_settings()
        repo = PostgresRepository(settings.postgres_dsn)
        neo4j_client = Neo4jClient(
            settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password
        )
        repo.upsert_patient_facts(fact_candidates)
        neo4j_client.upsert_fact_nodes(fact_candidates)
        self.status = f"Upserted {len(fact_candidates)} facts"
        return {"facts_upserted": len(fact_candidates)}
