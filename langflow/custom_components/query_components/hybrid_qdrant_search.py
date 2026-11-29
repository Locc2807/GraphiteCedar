"""Qdrant Search component — dense vector retrieval against Qdrant clinical_chunks."""

from __future__ import annotations

from lfx.custom import Component
from lfx.io import HandleInput, IntInput, Output, StrInput
from lfx.schema import Data, DataFrame
from lfx.log.logger import logger


class QdrantSearch(Component):
    display_name = "Qdrant Search"
    description = "Dense vector search against Qdrant clinical_chunks."
    icon = "Qdrant"
    name = "QdrantSearch"

    inputs = [
        HandleInput(
            name="embedding",
            display_name="Embedding Model",
            info="Embeddings handle for query-time dense encoding.",
            input_types=["Embeddings"],
            required=True,
        ),
        HandleInput(
            name="search_query",
            display_name="Search Query",
            info="User query text (Message).",
            input_types=["Message", "Data"],
            required=True,
        ),
        HandleInput(
            name="analysis",
            display_name="Query Analysis",
            info="QueryAnalysis JSON; provides vector_filter hints (chunk_type, date) and patient_scope for Qdrant filtering.",
            input_types=["Data"],
            required=True,
        ),
        IntInput(
            name="number_of_results",
            display_name="Number of Results",
            info="Top-k results to return.",
            value=10,
        ),
        StrInput(
            name="vector_name",
            display_name="Dense Vector Name",
            info="The name of the dense vector space in Qdrant (leave empty for default unnamed vector).",
            value="",
            advanced=True,
        ),
        StrInput(
            name="collection_name",
            display_name="Collection Name",
            info="Qdrant collection name.",
            value="clinical_chunks",
        ),
        StrInput(
            name="host",
            display_name="Qdrant Host",
            info="Qdrant hostname (use 'qdrant' inside Docker).",
            value="qdrant",
        ),
        StrInput(
            name="port",
            display_name="Qdrant Port",
            info="Qdrant HTTP port.",
            value="6333",
        ),
    ]

    outputs = [
        Output(display_name="Search Results", name="search_results", method="search"),
    ]

    def search(self) -> DataFrame:
        from qdrant_client import QdrantClient, models

        # Extract query text
        q = self.search_query
        if hasattr(q, "data") and isinstance(q.data, dict):
            query_text = str(q.data.get("query") or q.data.get("text") or "")
        elif hasattr(q, "text"):
            query_text = q.text
        elif isinstance(q, str):
            query_text = q
        elif isinstance(q, dict):
            query_text = q.get("text", "")
        else:
            query_text = str(q or "")

        if not query_text.strip():
            logger.warning("Search query is empty! Falling back to dummy string.")
            query_text = "sample text"

        # Extract analysis payload for filters
        raw: dict = {}
        val = self.analysis
        if val is not None:
            if isinstance(val, list) and val:
                val = val[0]
            if hasattr(val, "data") and isinstance(val.data, dict):
                raw = val.data
            elif isinstance(val, dict):
                raw = val

        if self.analysis is not None and not raw:
            return DataFrame([])

        # Build filter from analysis patient_scope and vector_filter hints
        patient_ref = raw.get("patient_scope") or ""
        filter_conditions = []
        if patient_ref:
            filter_conditions.append(
                models.FieldCondition(
                    key="patient_ref_code",
                    match=models.MatchValue(value=str(patient_ref)),
                )
            )

        vector_filter = raw.get("vector_filter", {}) or {}
        chunk_type = vector_filter.get("chunk_type")
        if chunk_type:
            filter_conditions.append(
                models.FieldCondition(
                    key="chunk_type",
                    match=models.MatchValue(value=str(chunk_type)),
                )
            )
        date_val = vector_filter.get("date")
        if date_val:
            filter_conditions.append(
                models.FieldCondition(
                    key="date",
                    match=models.MatchValue(value=str(date_val)),
                )
            )

        query_filter = models.Filter(must=filter_conditions) if filter_conditions else None

        client = QdrantClient(host=self.host, port=int(self.port))
        k = int(self.number_of_results or 10)

        # Dense Vector Generation
        if not self.embedding:
            raise ValueError("Embedding Model handle is strictly required for dense vectors.")

        dense_vec = list(self.embedding.embed_query(query_text))

        # Get specified vector name (None means default unnamed vector)
        v_name = self.vector_name.strip() if self.vector_name else None

        # Dense Search
        resp = client.query_points(
            collection_name=self.collection_name,
            query=dense_vec,
            using=v_name,
            query_filter=query_filter,
            with_payload=True,
            limit=k,
        )
        results = self._format_results(resp.points, source_type="vector (dense)")
        return DataFrame(results)

    @staticmethod
    def _payload_field(payload: dict, key: str, fallback_keys: list[str] | None = None) -> str:
        val = payload.get(key)
        if val is not None and val != "":
            return str(val)

        metadata = payload.get("metadata")
        if isinstance(metadata, dict):
            val = metadata.get(key)
            if val is not None and val != "":
                return str(val)

        if fallback_keys:
            for fk in fallback_keys:
                val = payload.get(fk)
                if val is not None and val != "":
                    return str(val)
        return ""

    def _format_results(self, points, source_type: str) -> list[dict]:
        results = []
        for point in points:
            payload = point.payload or {}
            results.append(
                {
                    "text": self._payload_field(payload, "text", fallback_keys=["page_content"]),
                    "chunk_ref_code": self._payload_field(payload, "chunk_ref_code"),
                    "patient_ref_code": self._payload_field(payload, "patient_ref_code"),
                    "examination_ref_code": self._payload_field(payload, "examination_ref_code"),
                    "chunk_type": self._payload_field(payload, "chunk_type"),
                    "source_ref_type": self._payload_field(payload, "source_ref_type"),
                    "source_ref_code": self._payload_field(payload, "source_ref_code"),
                    "date": self._payload_field(payload, "date"),
                    "score": float(point.score or 0.0),
                    "source": source_type,
                }
            )
        results.sort(key=lambda d: d.get("score", 0.0), reverse=True)
        return results
