from clinical_rag.clients import Neo4jClient
from clinical_rag.postgres_repo import PostgresRepository
from clinical_rag.config import get_settings
from lfx.custom import Component
from lfx.io import DataInput, Output
from lfx.schema import Data


class FactNodeUpserter(Component):
    display_name = "Fact Node Upserter"
    description = "Upsert fact nodes to Neo4j and PostgreSQL."
    icon = "save"

    inputs = [
        DataInput(name="fact_candidates", display_name="Fact Candidates", info="List of fact candidates."),
    ]

    outputs = [
        Output(display_name="Upsert Report", name="upsert_report", method="upsert"),
    ]

    def upsert(self) -> Data:
        facts = self.fact_candidates
        if isinstance(facts, Data):
            facts = facts.data.get("fact_candidates")
        settings = get_settings()
        neo4j = Neo4jClient(settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password)
        postgres = PostgresRepository(settings.postgres_dsn)
        neo4j.upsert_fact_nodes(facts)
        postgres.upsert_patient_facts(facts)
        return Data(data={"upsert_report": {"upserted": len(facts)}})
