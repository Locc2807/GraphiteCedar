"""Infrastructure clients: Embedding, LLM, Qdrant, Neo4j.

Uses official SDKs following dependency resolution priority:
  1. Langflow built-in component  (for Langflow flows — not applicable here)
  2. Langchain                    (for Python code)
  3. Python SDK/library            (openai, qdrant-client, neo4j)
  4. Write custom                  (last resort)

For this module: openai SDK for Embedding/LLM (OpenAI-compatible endpoints),
qdrant-client SDK for vector store, neo4j driver for graph (unchanged).
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any, TypeVar

from pydantic import BaseModel

from .models import ClinicalChunk
from .qdrant_payload import build_qdrant_payload, make_qdrant_point_id

logger = logging.getLogger(__name__)


class ExternalServiceError(RuntimeError):
    pass


def _openai_base_url(base_url: str) -> str:
    """Normalize base_url for the OpenAI SDK.

    The openai SDK expects the /v1 root and appends /embeddings,
    /chat/completions etc.  Settings may provide either the /v1 root
    or the full /v1/embeddings path — strip the suffix in that case.
    """
    url = base_url.rstrip("/")
    # Strip /embeddings or /chat/completions suffixes that callers may include
    for suffix in ("/embeddings", "/chat/completions", "/completions"):
        if url.endswith(suffix):
            url = url[: -len(suffix)]
    return url


# ============================================================================
# Embedding Client (BGE-m3 via NVIDIA/vLLM — OpenAI-compatible endpoint)
# ============================================================================

class EmbeddingClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        *,
        timeout: float = 60.0,
    ):
        from openai import OpenAI

        self.model = model
        self._client = OpenAI(
            base_url=_openai_base_url(base_url),
            api_key=api_key,
            timeout=timeout,
        )

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            resp = self._client.embeddings.create(model=self.model, input=texts)
        except Exception as exc:
            raise ExternalServiceError(f"embedding request failed: {exc}") from exc
        vectors = [item.embedding for item in resp.data]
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
    T = TypeVar("T", bound=BaseModel)

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        *,
        timeout: float = 120.0,
    ):
        from openai import OpenAI

        self.model = model
        self._client = OpenAI(
            base_url=_openai_base_url(base_url),
            api_key=api_key,
            timeout=timeout,
        )

    def complete_text(self, system_prompt: str, user_prompt: str) -> str:
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0,
                stream=False,
            )
        except Exception as exc:
            raise ExternalServiceError(f"LLM request failed: {exc}") from exc
        message = response.choices[0].message
        content = message.content
        if content is None:
            content = getattr(message, "reasoning_content", None)
        if content is None:
            raise ExternalServiceError("LLM returned no content")
        return content.strip()

    def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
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

    def complete_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_model: type[T],
    ) -> T:
        """Send a request to the LLM and return the response parsed as *schema_model*.

        Uses OpenAI ``client.beta.chat.completions.parse`` to enforce structured outputs.
        This provides type safety, validation, and auto-completion hints.

        Raises ``ExternalServiceError`` on network failure, validation errors,
        or empty response.
        """
        try:
            response = self._client.beta.chat.completions.parse(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0,
                response_format=schema_model,
            )
        except Exception as exc:
            raise ExternalServiceError(f"LLM structured request failed: {exc}") from exc

        message = response.choices[0].message
        if message.refusal:
            raise ExternalServiceError(f"Model refused to generate structured output: {message.refusal}")

        parsed = message.parsed
        if parsed is None:
            # Fallback: try manual parsing of raw content if client parsing failed
            # but response was returned.
            content = message.content
            if content is None:
                raise ExternalServiceError("LLM returned no content for structured output")
            try:
                import json
                raw = json.loads(content)
                return schema_model.model_validate(raw)
            except Exception as parse_exc:
                raise ExternalServiceError(f"Failed to parse fallback structured output: {parse_exc}") from parse_exc

        return parsed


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
        "is_abnormal",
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
        )
        for field in self.PAYLOAD_INDEX_FIELDS:
            field_type = models.PayloadSchemaType.KEYWORD
            if field == "is_abnormal":
                field_type = models.PayloadSchemaType.BOOL
            elif field == "date":
                field_type = models.PayloadSchemaType.DATETIME
            self._client.create_payload_index(
                collection_name=self.collection,
                field_name=field,
                field_schema=field_type,
            )

    def upsert_chunks(
        self, chunks: list[ClinicalChunk], embeddings: list[list[float]]
    ) -> None:
        from qdrant_client import models

        points = [
            models.PointStruct(
                id=make_qdrant_point_id(chunk.tenant_id, chunk.chunk_ref_code),
                vector={"text_dense": vector},
                payload=build_qdrant_payload(chunk),
            )
            for chunk, vector in zip(chunks, embeddings, strict=True)
        ]
        self._client.upsert(
            collection_name=self.collection,
            points=points,
            wait=True,
        )

    def search(
        self,
        query_vector: list[float],
        *,
        patient_ref_code: str | None = None,
        chunk_types: list[str] | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        from qdrant_client import models

        conditions: list[models.Condition] = []
        if patient_ref_code:
            conditions.append(
                models.FieldCondition(
                    key="patient_ref_code",
                    match=models.MatchValue(value=patient_ref_code),
                )
            )
        if chunk_types:
            conditions.append(
                models.FieldCondition(
                    key="chunk_type",
                    match=models.MatchAny(any=chunk_types),
                )
            )
        qfilter = models.Filter(must=conditions) if conditions else None
        try:
            result = self._client.query_points(
                collection_name=self.collection,
                query=query_vector,
                query_filter=qfilter,
                limit=limit,
                with_payload=True,
            )
        except Exception as exc:
            raise ExternalServiceError(f"Qdrant search failed: {exc}") from exc
        return [
            {
                "chunk_ref_code": p.payload.get("chunk_ref_code"),
                "text": p.payload.get("text", ""),
                "score": p.score,
                "payload": dict(p.payload) if p.payload else {},
            }
            for p in result.points
        ]

    def health(self) -> bool:
        return self._client.collection_exists(self.collection)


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
