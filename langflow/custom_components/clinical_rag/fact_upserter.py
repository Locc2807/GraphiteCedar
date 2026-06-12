from __future__ import annotations

from .base import ThinComponent


class FactNodeUpserter(ThinComponent):
    display_name = "FactNodeUpserter"
    name = "FactNodeUpserter"
    category = "Clinical RAG / Memory"

    def run(self, repository, neo4j_client, fact_candidates):
        repository.upsert_patient_facts(fact_candidates)
        neo4j_client.upsert_fact_nodes(fact_candidates)
        return {"facts_upserted": len(fact_candidates)}
