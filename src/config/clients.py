"""Infrastructure clients: Qdrant, Neo4j, Embedder.

Uses official SDKs following dependency resolution priority:
  1. Langflow built-in component  (for Langflow flows — not applicable here)
  2. Langchain                    (for Python code)
  3. Python SDK/library            (qdrant-client, neo4j, openai)
  4. Write custom                  (last resort)
"""
from __future__ import annotations

import logging
from typing import Any, Sequence

from config.models import ClinicalChunk
from config.qdrant_payload import build_qdrant_payload, make_qdrant_point_id

logger = logging.getLogger(__name__)


# ============================================================================
# Qdrant Client (official qdrant-client SDK)
# ============================================================================

class QdrantClient:
    PAYLOAD_INDEX_FIELDS = [
        "tenant_id",
        "patient_ref_code",
        "examination_ref_code",
        "chunk_ref_code",
        "chunk_type",
        "source_ref_type",
        "source_ref_code",
        "date",
    ]

    def __init__(
        self,
        url: str,
        collection: str,
        *,
        timeout: float = 60.0,
    ):
        from qdrant_client import QdrantClient as _QdrantClient

        self.collection = collection
        self._client = _QdrantClient(url=url, timeout=timeout)

    def ensure_collection(self, vector_size: int = 1024) -> None:
        from qdrant_client import models

        if self._client.collection_exists(self.collection):
            return
        self._client.create_collection(
            collection_name=self.collection,
            vectors_config={
                "text_dense": models.VectorParams(
                    size=vector_size, distance=models.Distance.COSINE
                ),
            },
            sparse_vectors_config={
                "text_sparse": models.SparseVectorParams(),
            },
            quantization_config=models.ScalarQuantization(
                scalar=models.ScalarQuantizationConfig(
                    type=models.ScalarType.INT8,
                    quantile=0.99,
                    always_ram=True,
                )
            ),
        )
        for field in self.PAYLOAD_INDEX_FIELDS:
            field_type = models.PayloadSchemaType.KEYWORD
            if field == "date":
                field_type = models.PayloadSchemaType.DATETIME
            self._client.create_payload_index(
                collection_name=self.collection,
                field_name=field,
                field_schema=field_type,
            )

    def health(self) -> bool:
        return self._client.collection_exists(self.collection)

    def upsert_chunks(
        self,
        chunks: Sequence[ClinicalChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> int:
        """Upsert clinical chunks with dense embeddings into Qdrant.

        Returns the number of points upserted.
        """
        from qdrant_client import models

        points = []
        for chunk, vector in zip(chunks, embeddings):
            point_id = make_qdrant_point_id(chunk.tenant_id, chunk.chunk_ref_code)
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector={"text_dense": list(vector)},
                    payload=build_qdrant_payload(chunk),
                )
            )
        self._client.upsert(
            collection_name=self.collection,
            points=points,
        )
        return len(points)


# ============================================================================
# Embedder (OpenAI-compatible /v1/embeddings endpoint)
# ============================================================================

class Embedder:
    """Thin wrapper around an OpenAI-compatible /v1/embeddings endpoint."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str = "",
        dimension: int = 1024,
    ):
        from openai import OpenAI

        self.model = model
        self.dimension = dimension
        self._client = OpenAI(base_url=base_url, api_key=api_key or "unused")

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Return dense embeddings for a list of texts."""
        resp = self._client.embeddings.create(
            model=self.model,
            input=texts,
        )
        return [item.embedding for item in resp.data]

    def health(self) -> bool:
        """Probe the embedding endpoint with a single token."""
        try:
            self.embed_texts(["health"])
            return True
        except Exception:
            return False


# ============================================================================
# Neo4j Client (Python driver)
# ============================================================================

class Neo4jClient:
    PATIENT_LABELS = {
        "Patient", "Examination", "ImagingReport", "LabPanel",
        "LabResult", "Prescription", "Medication",
    }
    PATIENT_RELS = {
        "HAS_EXAMINATION", "HAS_IMAGING_REPORT", "HAS_LAB_PANEL",
        "HAS_RESULT", "HAS_PRESCRIPTION", "HAS_MEDICATION",
        "NEXT_EXAMINATION",
    }
    KNOWLEDGE_LABELS = {
        "Drug", "Disease", "Symptom", "LabMarker", "Guideline",
    }
    KNOWLEDGE_RELS = {
        "TREATS", "CONTRAINDICATED_FOR", "INTERACTS_WITH",
        "CAUSES", "HAS_LAB_MARKER", "RECOMMENDS", "IS_A",
        "IS_DRUG", "IS_MARKER", "HAS_DIAGNOSIS",
    }

    def __init__(self, uri: str, user: str, password: str):
        self.uri = uri
        self.user = user
        self.password = password
        self._driver = None

    @property
    def driver(self):
        if self._driver is None:
            from neo4j import GraphDatabase
            self._driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
        return self._driver

    def apply_constraints(self, cypher_text: str) -> None:
        statements: list[str] = []
        current: list[str] = []
        for line in cypher_text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("//"):
                continue
            if stripped.upper().startswith("CREATE ") and current:
                statements.append("\n".join(current))
                current = []
            current.append(stripped)
        if current:
            statements.append("\n".join(current))
        with self.driver.session() as session:
            for stmt in statements:
                session.run(stmt)

    def upsert_patient_graph(self, nodes: list[dict], relationships: list[dict]) -> None:
        with self.driver.session() as session:
            for node in nodes:
                label = node["label"]
                props = node["properties"]
                session.run(
                    f"MERGE (n:{label} {{ref_code: $ref_code}}) SET n += $props",
                    ref_code=props.get("ref_code"),
                    props=props,
                )
            for rel in relationships:
                session.run(
                    "MATCH (a {ref_code: $start}) MATCH (b {ref_code: $end}) "
                    f"MERGE (a)-[:{rel['type']}]->(b)",
                    start=rel["start_ref"],
                    end=rel["end_ref"],
                )

    def execute_query(self, cypher: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        with self.driver.session() as session:
            result = session.run(cypher, params or {})
            return [record.data() for record in result]

    def health(self) -> bool:
        with self.driver.session() as session:
            return bool(session.run("RETURN 1 AS ok").single()["ok"])

    def close(self) -> None:
        if self._driver is not None:
            self._driver.close()
