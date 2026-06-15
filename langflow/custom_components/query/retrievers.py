from __future__ import annotations

try:
    from clinical_rag.clients import Neo4jClient, OpenAIEmbeddingClient, QdrantClient
    from clinical_rag.config import get_settings

    _HAS_CLINICAL_RAG = True
except Exception:
    _HAS_CLINICAL_RAG = False

try:
    from lfx.custom import Component
    from lfx.io import DataInput, Output, StrInput
except Exception:
    Component = object

    class _Stub:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    DataInput = _Stub
    Output = _Stub
    StrInput = _Stub


def _unwrap(value):
    if hasattr(value, "data") and isinstance(value.data, dict):
        if "value" in value.data:
            return value.data["value"]
    return value


def _unwrap_route_plan(value):
    """Route plans may be passed as objects or Data wrappers."""
    value = _unwrap(value)
    # If the upstream component returned a dict under a route_plan key, extract it.
    if isinstance(value, dict) and "route_plan" in value:
        return value["route_plan"]
    return value


class PatientResolver(Component):
    display_name = "Patient Resolver"
    name = "PatientResolver"
    description = "Resolve target patient from explicit input/session context."
    icon = "user"
    category = "Clinical RAG / Query"
    inputs = [
        StrInput(
            name="user_query",
            display_name="User Query",
            info="The user's natural language query.",
        ),
        StrInput(
            name="explicit_patient_ref_code",
            display_name="Explicit Patient Ref Code",
            info="Explicit patient reference if known.",
            required=False,
        ),
    ]
    outputs = [
        Output(display_name="Patient Ref Code", name="patient_ref_code", method="resolve_patient"),
        Output(display_name="Confidence", name="confidence", method="resolve_confidence"),
    ]

    def resolve_patient(self):
        explicit = getattr(self, "explicit_patient_ref_code", None)
        return explicit

    def resolve_confidence(self):
        explicit = getattr(self, "explicit_patient_ref_code", None)
        return 1.0 if explicit else 0.0


class Neo4jClinicalRetriever(Component):
    display_name = "Neo4j Clinical Retriever"
    name = "Neo4jClinicalRetriever"
    description = "Execute parameterized Cypher templates for trends, latest facts, timelines, medications, memory facts."
    icon = "network"
    category = "Clinical RAG / Query"
    inputs = [
        DataInput(
            name="route_plan",
            display_name="Route Plan",
            info="Structured route plan from the query router.",
        ),
    ]
    outputs = [Output(display_name="Graph Results", name="graph_results", method="run")]

    def run(self):
        if not _HAS_CLINICAL_RAG:
            msg = "clinical_rag package not available"
            raise ImportError(msg)
        route_plan = _unwrap_route_plan(self.route_plan)
        settings = get_settings()
        client = Neo4jClient(
            settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password
        )
        results = client.latest_graph_evidence(route_plan.patient_ref_code, route_plan)
        self.status = f"Retrieved {len(results)} graph results"
        return results


class QdrantHybridRetriever(Component):
    display_name = "Qdrant Hybrid Retriever"
    name = "QdrantHybridRetriever"
    description = (
        "Dense+sparse retrieval with payload filters; return chunk_ref_code and score."
    )
    icon = "search"
    category = "Clinical RAG / Query"
    inputs = [
        DataInput(
            name="route_plan",
            display_name="Route Plan",
            info="Structured route plan from the query router.",
        ),
        StrInput(
            name="query_text",
            display_name="Query Text",
            info="The query text to embed and search.",
        ),
        StrInput(
            name="hyde_text",
            display_name="HyDE Text",
            info="Optional hypothetical document text.",
            required=False,
        ),
    ]
    outputs = [Output(display_name="Candidates", name="candidates", method="run")]

    def run(self):
        if not _HAS_CLINICAL_RAG:
            msg = "clinical_rag package not available"
            raise ImportError(msg)
        route_plan = _unwrap_route_plan(self.route_plan)
        query_text = getattr(self, "query_text", "")
        hyde_text = getattr(self, "hyde_text", None)
        settings = get_settings()
        text_to_embed = hyde_text or query_text
        embedder = OpenAIEmbeddingClient(
            settings.embedding_base_url,
            settings.embedding_api_key,
            settings.embedding_model,
        )
        vectors = embedder.embed_texts([text_to_embed]) if text_to_embed else [[]]
        query_vector = vectors[0] if vectors else []
        qdrant_client = QdrantClient(settings.qdrant_url, settings.qdrant_collection)
        results = qdrant_client.search(
            query_vector,
            patient_ref_code=route_plan.patient_ref_code,
            chunk_types=route_plan.chunk_types,
        )
        self.status = f"Retrieved {len(results)} Qdrant candidates"
        return results
