from clinical_rag.clients import Neo4jClient, QdrantClient, EmbeddingClient
from clinical_rag.config import get_settings
from lfx.custom import Component
from lfx.io import DataInput, Output, StrInput
from lfx.schema import Data


class PatientResolver(Component):
    display_name = "Patient Resolver"
    description = "Resolve patient reference code from query."
    icon = "user"

    inputs = [
        StrInput(name="query", display_name="Query", info="User query text."),
        StrInput(name="explicit_patient_ref_code", display_name="Explicit Patient Ref Code", info="Explicit patient ref code.", required=False),
    ]

    outputs = [
        Output(display_name="Patient Ref Code", name="patient_ref_code", method="resolve_patient"),
        Output(display_name="Confidence", name="confidence", method="resolve_confidence"),
    ]

    def resolve_patient(self) -> Data:
        return Data(data={"patient_ref_code": self.explicit_patient_ref_code or ""})

    def resolve_confidence(self) -> Data:
        return Data(data={"confidence": 1.0 if self.explicit_patient_ref_code else 0.0})


class Neo4jClinicalRetriever(Component):
    display_name = "Neo4j Clinical Retriever"
    description = "Retrieve clinical data from Neo4j."
    icon = "network"

    inputs = [
        DataInput(name="route_plan", display_name="Route Plan", info="Route plan from router."),
    ]

    outputs = [
        Output(display_name="Graph Results", name="graph_results", method="retrieve"),
    ]

    def retrieve(self) -> Data:
        route = self.route_plan
        if isinstance(route, Data):
            route = route.data.get("route_plan")
        settings = get_settings()
        client = Neo4jClient(settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password)
        patient_ref_code = route.get("patient_ref_code") if isinstance(route, dict) else getattr(route, "patient_ref_code", None)
        results = client.latest_graph_evidence(patient_ref_code, route)
        return Data(data={"graph_results": results})


class QdrantHybridRetriever(Component):
    display_name = "Qdrant Hybrid Retriever"
    description = "Retrieve chunks from Qdrant using hybrid search."
    icon = "search"

    inputs = [
        DataInput(name="route_plan", display_name="Route Plan", info="Route plan from router."),
        StrInput(name="query_text", display_name="Query Text", info="Query text to embed and search."),
        StrInput(name="hyde_text", display_name="HyDE Text", info="Optional HyDE text.", required=False),
    ]

    outputs = [
        Output(display_name="Candidates", name="candidates", method="retrieve"),
    ]

    def retrieve(self) -> Data:
        route = self.route_plan
        if isinstance(route, Data):
            route = route.data.get("route_plan")
        settings = get_settings()
        embedder = EmbeddingClient(settings.embedding_base_url, settings.embedding_api_key, settings.embedding_model)
        text_to_embed = self.hyde_text or self.query_text
        query_vector = embedder.embed_texts([text_to_embed])[0]
        client = QdrantClient(settings.qdrant_url, settings.qdrant_collection)
        patient_ref_code = route.get("patient_ref_code") if isinstance(route, dict) else getattr(route, "patient_ref_code", None)
        chunk_types = route.get("chunk_types", []) if isinstance(route, dict) else getattr(route, "chunk_types", [])
        results = client.search(query_vector, patient_ref_code=patient_ref_code, chunk_types=chunk_types)
        return Data(data={"candidates": results})
