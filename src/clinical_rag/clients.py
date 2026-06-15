from __future__ import annotations

import json
import logging
from typing import Any

import httpx

from .models import ClinicalChunk, FactCandidate
from .qdrant_payload import build_qdrant_payload, make_qdrant_point_id

logger = logging.getLogger(__name__)


class ExternalServiceError(RuntimeError):
    pass


class EmbeddingClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        *,
        timeout: float = 60.0,
        http_client: httpx.Client | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.http = http_client or httpx.Client(timeout=timeout)

    def embed_texts(self, texts: list[str], mode: str = "dense") -> list[list[float]]:
        if not texts:
            return []
        response = self.http.post(
            f"{self.base_url}/embeddings",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "input": texts},
        )
        if response.status_code >= 400:
            raise ExternalServiceError(
                f"embedding request failed: {response.status_code} {response.text}"
            )
        data = response.json().get("data", [])
        vectors = [item["embedding"] for item in data]
        if len(vectors) != len(texts):
            raise ExternalServiceError(
                "embedding response length does not match input length"
            )
        return vectors

    def detect_dimension(self) -> int:
        return len(self.embed_texts(["dimension probe"])[0])


class OpenAILLMClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        *,
        timeout: float = 60.0,
        http_client: httpx.Client | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.http = http_client or httpx.Client(timeout=timeout)

    def complete_text(self, system_prompt: str, user_prompt: str) -> str:
        response = self.http.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0,
            },
        )
        if response.status_code >= 400:
            raise ExternalServiceError(
                f"LLM request failed: {response.status_code} {response.text}"
            )
        raw = response.text
        # Some endpoints append SSE data markers after the JSON object
        if "data: [DONE]" in raw:
            raw = raw[: raw.index("data: [DONE]")].strip().rstrip(",")
        # Also strip leading data: prefix lines that sometimes appear before JSON
        lines = []
        for line in raw.splitlines():
            stripped = line.strip()
            if stripped.startswith("data: ") and stripped != "data: [DONE]":
                # Try to extract JSON after data: prefix
                json_part = stripped[6:]
                if json_part.startswith("{"):
                    lines.append(json_part)
                    continue
            lines.append(line)
        raw = "\n".join(lines)
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            # Last resort: try regex to find a JSON object
            import re
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                data = json.loads(match.group())
            else:
                raise ExternalServiceError(
                    f"LLM returned non-JSON: {raw[:300]}"
                )
        content = data["choices"][0]["message"].get("content")
        # Some reasoning models put the response in reasoning_content instead of content
        if content is None:
            content = data["choices"][0]["message"].get("reasoning_content")
            if content is None:
                content = data["choices"][0]["message"].get("reasoning")
        if content is None:
            raise ExternalServiceError(
                f"LLM returned no content in message: {raw[:300]}"
            )
        return content.strip()

    def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        text = self.complete_text(system_prompt, user_prompt)
        # Strip markdown code block fences if present
        stripped = text.strip()
        if stripped.startswith("```"):
            # Remove opening fence (e.g. ```json or ```)
            first_newline = stripped.find("\n")
            if first_newline != -1:
                stripped = stripped[first_newline + 1 :]
            # Remove closing fence
            closing = stripped.rfind("```")
            if closing != -1:
                stripped = stripped[:closing]
            stripped = stripped.strip()
        try:
            return json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ExternalServiceError(
                f"LLM returned invalid JSON: {text[:300]}"
            ) from exc


class QdrantClient:
    PAYLOAD_INDEX_FIELDS = [
        "tenant_id",
        "patient_ref_code",
        "chunk_ref_code",
        "chunk_type",
        "date",
        "source_ref_type",
        "source_ref_code",
        "examination_ref_code",
        "is_abnormal",
    ]

    def __init__(
        self,
        url: str,
        collection: str,
        *,
        timeout: float = 60.0,
        http_client: httpx.Client | None = None,
    ):
        self.url = url.rstrip("/")
        self.collection = collection
        self.http = http_client or httpx.Client(timeout=timeout)

    def ensure_collection(self, vector_size: int) -> None:
        # Check if collection already exists
        check_response = self.http.get(f"{self.url}/collections/{self.collection}")
        if check_response.status_code == 200:
            # Collection exists, skip creation and index creation
            return
        
        # Create collection with both dense and sparse vectors for hybrid search
        body = {
            "vectors": {"size": vector_size, "distance": "Cosine"},
            "sparse_vectors": {"sparse": {}}
        }
        response = self.http.put(f"{self.url}/collections/{self.collection}", json=body)
        if response.status_code >= 400 and response.status_code != 409:
            raise ExternalServiceError(
                f"Qdrant collection create failed: {response.status_code} {response.text}"
            )
        
        # Only create payload indexes if we just created the collection
        for field in self.PAYLOAD_INDEX_FIELDS:
            schema = "bool" if field == "is_abnormal" else "keyword"
            self.http.put(
                f"{self.url}/collections/{self.collection}/index",
                json={"field_name": field, "field_schema": schema},
            )

    def upsert_chunks(
        self, chunks: list[ClinicalChunk], embeddings: list[list[float]]
    ) -> None:
        points = [
            {
                "id": make_qdrant_point_id(chunk.tenant_id, chunk.chunk_ref_code),
                "vector": vector,
                "payload": build_qdrant_payload(chunk),
            }
            for chunk, vector in zip(chunks, embeddings, strict=True)
        ]
        response = self.http.put(
            f"{self.url}/collections/{self.collection}/points?wait=true",
            json={"points": points},
        )
        if response.status_code >= 400:
            raise ExternalServiceError(
                f"Qdrant upsert failed: {response.status_code} {response.text}"
            )

    def search(
        self,
        query_vector: list[float],
        *,
        patient_ref_code: str | None,
        chunk_types: list[str],
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        must = []
        if patient_ref_code:
            must.append(
                {"key": "patient_ref_code", "match": {"value": patient_ref_code}}
            )
        if chunk_types:
            must.append({"key": "chunk_type", "match": {"any": chunk_types}})
        body: dict[str, Any] = {
            "vector": query_vector,
            "limit": limit,
            "with_payload": True,
        }
        if must:
            body["filter"] = {"must": must}
        response = self.http.post(
            f"{self.url}/collections/{self.collection}/points/search", json=body
        )
        if response.status_code >= 400:
            raise ExternalServiceError(
                f"Qdrant search failed: {response.status_code} {response.text}"
            )
        results = response.json().get("result", [])
        return [
            {
                "chunk_ref_code": item.get("payload", {}).get("chunk_ref_code"),
                "score": item.get("score", 0),
                "payload": item.get("payload", {}),
            }
            for item in results
        ]

    def health(self) -> bool:
        return (
            self.http.get(f"{self.url}/collections/{self.collection}").status_code < 500
        )


class LangflowClient:
    def __init__(
        self,
        url: str,
        api_key: str = "",
        *,
        timeout: float = 60.0,
        http_client: httpx.Client | None = None,
    ):
        self.url = url.rstrip("/")
        self.api_key = api_key
        self.http = http_client or httpx.Client(timeout=timeout)

    def _headers(self) -> dict[str, str]:
        return {"x-api-key": self.api_key} if self.api_key else {}

    def list_flows(self) -> list[dict[str, Any]]:
        response = self.http.get(f"{self.url}/api/v1/flows", headers=self._headers())
        if response.status_code >= 400:
            raise ExternalServiceError(
                f"Langflow list failed: {response.status_code} {response.text}"
            )
        data = response.json()
        return data if isinstance(data, list) else data.get("flows", [])

    def get_flow(self, flow_id: str) -> dict[str, Any]:
        response = self.http.get(
            f"{self.url}/api/v1/flows/{flow_id}", headers=self._headers()
        )
        if response.status_code >= 400:
            raise ExternalServiceError(
                f"Langflow get failed: {response.status_code} {response.text}"
            )
        return response.json()

    def run_flow(self, flow_id: str, inputs: dict[str, Any]) -> dict[str, Any]:
        response = self.http.post(
            f"{self.url}/api/v1/run/{flow_id}", headers=self._headers(), json=inputs
        )
        if response.status_code >= 400:
            raise ExternalServiceError(
                f"Langflow run failed: {response.status_code} {response.text}"
            )
        return response.json()


class Neo4jClient:
    ALLOWED_GRAPH_LABELS = {
        "Patient",
        "Encounter",
        "LabPanel",
        "LabObservation",
        "LabTestConcept",
        "ImagingStudy",
        "ImagingFinding",
        "BodyStructure",
        "Prescription",
        "MedicationOrder",
        "DrugConcept",
        "DiagnosisMention",
        "ConditionConcept",
    }
    ALLOWED_GRAPH_RELATIONSHIP_TYPES = {
        "HAS_ENCOUNTER",
        "NEXT_ENCOUNTER",
        "HAS_LAB_PANEL",
        "HAS_OBSERVATION",
        "OF_TEST",
        "HAS_IMAGING",
        "HAS_FINDING",
        "INVOLVES_BODY_STRUCTURE",
        "HAS_PRESCRIPTION",
        "CONTAINS",
        "OF_DRUG",
        "HAS_DIAGNOSIS",
        "OF_CONDITION",
    }

    def __init__(self, uri: str, user: str, password: str):
        self.uri = uri
        self.user = user
        self.password = password
        self.driver = None

    def _driver(self):
        if self.driver is None:
            from neo4j import GraphDatabase

            self.driver = GraphDatabase.driver(
                self.uri, auth=(self.user, self.password)
            )
        return self.driver

    def apply_constraints(self, cypher_text: str = "") -> None:
        if not cypher_text:
            return
        statements: list[str] = []
        current: list[str] = []
        for line in cypher_text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("//"):
                continue
            if stripped.startswith("CREATE ") and current:
                statements.append("\n".join(current))
                current = []
            current.append(stripped)
        if current:
            statements.append("\n".join(current))
        with self._driver().session() as session:
            for statement in statements:
                session.run(statement)

    def upsert_graph(self, graph) -> None:
        for node in graph.nodes:
            label = node["label"]
            if label not in self.ALLOWED_GRAPH_LABELS:
                raise ValueError(f"Neo4j graph label is not allowed: {label!r}")
        for rel in graph.relationships:
            rel_type = rel["type"]
            if rel_type not in self.ALLOWED_GRAPH_RELATIONSHIP_TYPES:
                raise ValueError(
                    f"Neo4j graph relationship type is not allowed: {rel_type!r}"
                )

        with self._driver().session() as session:
            for node in graph.nodes:
                label = node["label"]
                props = node["properties"]
                session.run(
                    f"MERGE (n:{label} {{ref_code: $ref_code}}) SET n += $props",
                    ref_code=props.get("ref_code"),
                    props=props,
                )
            for rel in graph.relationships:
                session.run(
                    "MATCH (a {ref_code: $start_ref}) MATCH (b {ref_code: $end_ref}) "
                    f"MERGE (a)-[r:{rel['type']}]->(b)",
                    start_ref=rel["start_ref"],
                    end_ref=rel["end_ref"],
                )

    def upsert_fact_nodes(self, facts: list[FactCandidate]) -> None:
        with self._driver().session() as session:
            for fact in facts:
                ref_code = f"FACT:{fact.patient_ref_code}:{fact.normalized_content}"
                session.run(
                    "MERGE (p:Patient {ref_code: $patient_ref_code}) "
                    "MERGE (f:FactNode {ref_code: $ref_code}) SET f += $props "
                    "MERGE (p)-[:HAS_FACT]->(f)",
                    patient_ref_code=fact.patient_ref_code,
                    ref_code=ref_code,
                    props=fact.__dict__ | {"ref_code": ref_code, "status": "active"},
                )

    def latest_graph_evidence(
        self, patient_ref_code: str | None, route_plan: Any = None
    ) -> list[dict[str, Any]]:
        """Return recent encounter metadata from Neo4j for structured evidence.

        Matches the same interface as ``PostgresRepository.latest_graph_evidence``
        so the two can be used interchangeably in the query pipeline.
        """
        if not patient_ref_code:
            return []
        with self._driver().session() as session:
            result = session.run(
                "MATCH (e:Encounter) "
                "WHERE e.patient_ref_code = $prc "
                "RETURN e.ref_code AS examination_ref_code, "
                "       e.date AS date_of_examination "
                "ORDER BY e.date DESC LIMIT 5",
                prc=patient_ref_code,
            )
            return [record.data() for record in result]

    def health(self) -> bool:
        with self._driver().session() as session:
            return bool(session.run("RETURN 1 AS ok").single()["ok"])

    def close(self) -> None:
        if self.driver is not None:
            self.driver.close()
