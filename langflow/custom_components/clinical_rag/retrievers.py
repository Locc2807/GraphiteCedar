from __future__ import annotations

from .base import ThinComponent


class PatientResolver(ThinComponent):
    display_name = "PatientResolver"
    name = "PatientResolver"
    category = "Clinical RAG / Query"

    def run(self, user_query: str, explicit_patient_ref_code: str | None = None):
        return {"patient_ref_code": explicit_patient_ref_code, "confidence": 1.0 if explicit_patient_ref_code else 0.0}


class Neo4jClinicalRetriever(ThinComponent):
    display_name = "Neo4jClinicalRetriever"
    name = "Neo4jClinicalRetriever"
    category = "Clinical RAG / Retrieval"

    def run(self, repository, route_plan):
        return repository.latest_graph_evidence(route_plan.patient_ref_code, route_plan)


class QdrantHybridRetriever(ThinComponent):
    display_name = "QdrantHybridRetriever"
    name = "QdrantHybridRetriever"
    category = "Clinical RAG / Retrieval"

    def run(self, qdrant_client, query_vector, route_plan):
        return qdrant_client.search(query_vector, patient_ref_code=route_plan.patient_ref_code, chunk_types=route_plan.chunk_types)


class FactMemoryRetriever(ThinComponent):
    display_name = "FactMemoryRetriever"
    name = "FactMemoryRetriever"
    category = "Clinical RAG / Memory"

    def run(self, repository, patient_ref_code: str):
        return repository.active_facts(patient_ref_code)
