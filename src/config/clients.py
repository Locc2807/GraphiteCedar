"""Infrastructure clients: Embedding, LLM, Qdrant, Neo4j."""
from __future__ import annotations

import json
import logging
from typing import Any

import httpx

from .models import ClinicalChunk
from .qdrant_payload import build_qdrant_payload, make_qdrant_point_id

logger = logging.getLogger(__name__)


class ExternalServiceError(RuntimeError):
    pass


# ============================================================================
# Embedding Client (BGE-m3 via NVIDIA endpoint)
# ============================================================================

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

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        # Build URL: if base_url already ends with /embeddings, use as-is
        if self.base_url.endswith("/embeddings"):
            url = self.base_url
        else:
            url = f"{self.base_url}/embeddings"
        response = self.http.post(
            url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={"model": self.model, "input": texts},
        )
        if response.status_code >= 400:
            raise ExternalServiceError(
                f"embedding request failed: {response.status_code} {response.text[:500]}"
            )
        data = response.json().get("data", [])
        vectors = [item["embedding"] for item in data]
        if len(vectors) != len(texts):
            raise ExternalServiceError(
                f"embedding response length {len(vectors)} != input length {len(texts)}"
            )
        return vectors

    def detect_dimension(self) -> int:
        return len(self.embed_texts(["dimension probe"])[0])


# ============================================================================
# LLM Client (OpenAI-compatible chat completions)
# ============================================================================

class LLMClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        *,
        timeout: float = 120.0,
        http_client: httpx.Client | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.http = http_client or httpx.Client(timeout=timeout)

    def complete_text(self, system_prompt: str, user_prompt: str) -> str:
        response = self.http.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0,
                "stream": False,
            },
        )
        if response.status_code >= 400:
            raise ExternalServiceError(
                f"LLM request failed: {response.status_code} {response.text[:500]}"
            )
        # The endpoint may return SSE streaming chunks even when stream=false
        raw = response.text
        # Try parsing as a single JSON object first
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            # Handle SSE: concatenate content from all data: lines
            content_parts = []
            for line in raw.splitlines():
                line = line.strip()
                if line.startswith("data: ") and line != "data: [DONE]":
                    try:
                        chunk = json.loads(line[6:])
                        delta = chunk.get("choices", [{}])[0].get("delta", {})
                        if delta.get("content"):
                            content_parts.append(delta["content"])
                    except json.JSONDecodeError:
                        continue
            if not content_parts:
                # Try finding a JSON object in the raw text
                import re
                match = re.search(r'\{.*\}', raw, re.DOTALL)
                if match:
                    data = json.loads(match.group())
                else:
                    raise ExternalServiceError(f"LLM returned unparseable response: {raw[:300]}")
            else:
                return "".join(content_parts).strip()
        content = data["choices"][0]["message"].get("content")
        if content is None:
            content = data["choices"][0]["message"].get("reasoning_content")
        if content is None:
            raise ExternalServiceError(f"LLM returned no content: {response.text[:300]}")
        return content.strip()

    def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        import re

        text = self.complete_text(system_prompt, user_prompt)
        # Strip markdown code fences if present
        stripped = text.strip()
        if stripped.startswith("```"):
            first_nl = stripped.find("\n")
            if first_nl != -1:
                stripped = stripped[first_nl + 1:]
            closing = stripped.rfind("```")
            if closing != -1:
                stripped = stripped[:closing]
            stripped = stripped.strip()
        # Try direct parse first
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            pass
        # Try to extract the first JSON object from the text
        # (handles models that output reasoning + JSON, or multiple JSON blocks)
        match = re.search(r'\{[^{}]*"(?:user_intent|intent|query|retrieval_plan|answer|facts|is_safe)"[^}]*\}', stripped, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
        # Broader: find any balanced JSON object
        depth = 0
        start_idx = -1
        for i, ch in enumerate(stripped):
            if ch == '{':
                if depth == 0:
                    start_idx = i
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0 and start_idx >= 0:
                    try:
                        return json.loads(stripped[start_idx:i + 1])
                    except json.JSONDecodeError:
                        start_idx = -1
        raise ExternalServiceError(
            f"LLM returned invalid JSON: {text[:500]}"
        )


# ============================================================================
# Qdrant Client (REST API)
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

    def ensure_collection(self, vector_size: int = 1024) -> None:
        check = self.http.get(f"{self.url}/collections/{self.collection}")
        if check.status_code == 200:
            return  # already exists
        body = {
            "vectors": {
                "text_dense": {"size": vector_size, "distance": "Cosine"}
            },
            "sparse_vectors": {
                "text_sparse": {"modifier": "none"}
            },
        }
        resp = self.http.put(f"{self.url}/collections/{self.collection}", json=body)
        if resp.status_code >= 400 and resp.status_code != 409:
            raise ExternalServiceError(
                f"Qdrant collection create failed: {resp.status_code} {resp.text[:300]}"
            )
        for field in self.PAYLOAD_INDEX_FIELDS:
            schema = "bool" if field == "is_abnormal" else "keyword"
            if field == "date":
                schema = "datetime"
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
                "vector": {"text_dense": vector},
                "payload": build_qdrant_payload(chunk),
            }
            for chunk, vector in zip(chunks, embeddings, strict=True)
        ]
        resp = self.http.put(
            f"{self.url}/collections/{self.collection}/points?wait=true",
            json={"points": points},
        )
        if resp.status_code >= 400:
            raise ExternalServiceError(
                f"Qdrant upsert failed: {resp.status_code} {resp.text[:300]}"
            )

    def search(
        self,
        query_vector: list[float],
        *,
        patient_ref_code: str | None = None,
        chunk_types: list[str] | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        must = []
        if patient_ref_code:
            must.append({"key": "patient_ref_code", "match": {"value": patient_ref_code}})
        if chunk_types:
            must.append({"key": "chunk_type", "match": {"any": chunk_types}})
        body: dict[str, Any] = {
            "vector": {"name": "text_dense", "vector": query_vector},
            "limit": limit,
            "with_payload": True,
        }
        if must:
            body["filter"] = {"must": must}
        resp = self.http.post(
            f"{self.url}/collections/{self.collection}/points/search", json=body
        )
        if resp.status_code >= 400:
            raise ExternalServiceError(
                f"Qdrant search failed: {resp.status_code} {resp.text[:300]}"
            )
        results = resp.json().get("result", [])
        return [
            {
                "chunk_ref_code": item.get("payload", {}).get("chunk_ref_code"),
                "text": item.get("payload", {}).get("text", ""),
                "score": item.get("score", 0),
                "payload": item.get("payload", {}),
            }
            for item in results
        ]

    def health(self) -> bool:
        return (
            self.http.get(f"{self.url}/collections/{self.collection}").status_code < 500
        )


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


# ============================================================================
# Langflow SDK Client (official langflow_sdk package)
# ============================================================================

from langflow_sdk import Client as LangflowClient
