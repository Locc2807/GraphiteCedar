"""Hybrid Qdrant Search component - dense+sparse hybrid retrieval with RRF fusion."""

from __future__ import annotations

import threading

from lfx.custom import Component
from lfx.io import BoolInput, HandleInput, IntInput, Output, StrInput
from lfx.schema import Data, DataFrame
from lfx.log.logger import logger

from config.clients import resolve_qdrant_url
from config.config import get_settings
from retrieval.sparse_encoder import SparseEncoderUnavailable, get_sparse_encoder


_qclient_lock = threading.Lock()


class HybridQdrantSearch(Component):
    display_name = "Hybrid Qdrant Search"
    description = "Hybrid dense+sparse vector search against Qdrant clinical_chunks with RRF fusion."
    icon = "Qdrant"
    name = "HybridQdrantSearch"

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
        BoolInput(
            name="hybrid_search",
            display_name="Hybrid Search",
            info="If true, fuse dense+sparse via RRF; else dense-only.",
            value=True,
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
            info="Optional override. Leave empty to use QDRANT_URL (recommended).",
            value="",
        ),
        StrInput(
            name="port",
            display_name="Qdrant Port",
            info="Optional override, only used together with Qdrant Host (HTTP port).",
            value="",
        ),
    ]

    outputs = [
        Output(display_name="Search Results", name="search_results", method="search"),
    ]

    # One Qdrant client (and gRPC channel) per process instead of one per search.
    _qclient = None
    _qclient_key: tuple[str, bool] | None = None

    @classmethod
    def _get_qdrant_client(cls, url: str):
        prefer_grpc = get_settings().qdrant_prefer_grpc
        key = (url, prefer_grpc)
        with _qclient_lock:
            if cls._qclient is None or cls._qclient_key != key:
                from qdrant_client import QdrantClient

                cls._qclient = QdrantClient(url=url, prefer_grpc=prefer_grpc)
                cls._qclient_key = key
            return cls._qclient

    _sparse_unavailable_logged = False

    @classmethod
    def _get_bge_m3_model(cls, text: str) -> dict:
        """Sparse lexical weights for ``text`` from the shared, lazily loaded BGE-M3 encoder."""
        return get_sparse_encoder().encode_one(text)

    def _sparse_weights(self, query_text: str) -> dict:
        """Sparse weights for hybrid search, or ``{}`` when hybrid search cannot be used.

        Hybrid search needs (a) the HYBRID_SEARCH_ENABLED switch on, (b) the optional
        FlagEmbedding extra installed and (c) sparse vectors in the collection
        (``python -m ingestion.sparse_enrich``). Missing (a) or (b) degrades to
        dense-only search instead of failing the whole request.
        """
        if not (self.hybrid_search and get_settings().hybrid_search_enabled):
            return {}
        try:
            return self._get_bge_m3_model(query_text)
        except SparseEncoderUnavailable as exc:
            if not HybridQdrantSearch._sparse_unavailable_logged:
                HybridQdrantSearch._sparse_unavailable_logged = True
                logger.warning(
                    "Sparse encoder unavailable (%s); using dense-only search. "
                    "Install the 'sparse' extra to enable hybrid search.", exc,
                )
            return {}

    def search(self) -> DataFrame:
        from qdrant_client import models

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
            logger.warning("Search query is empty; returning no results.")
            return DataFrame([])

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

        # Fail closed: without a patient scope an unfiltered search would reach every
        # patient's chunks, so return nothing (SQL and memory retrieval do the same).
        patient_ref = raw.get("patient_scope") or ""
        if not patient_ref:
            logger.warning("Hybrid search requires a patient scope; returning no results.")
            return DataFrame([])

        # Build filter from patient_scope and vector_filter hints
        filter_conditions = [
            models.FieldCondition(
                key="patient_ref_code",
                match=models.MatchValue(value=str(patient_ref)),
            )
        ]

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

        client = self._get_qdrant_client(resolve_qdrant_url(self.host, self.port))
        k = int(self.number_of_results or 10)
        
        # Dense Vector Generation
        if not self.embedding:
            raise ValueError("Embedding Model handle is strictly required for dense vectors.")
            
        dense_vec = list(self.embedding.embed_query(query_text))
        
        # Get specified vector name (None means default unnamed vector)
        v_name = self.vector_name.strip() if self.vector_name else None

        sparse_lexical = self._sparse_weights(query_text)

        # Dense-Only Search
        if not sparse_lexical:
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

        # Hybrid Search (Dense + Sparse with RRF)
        pairs = sorted(
            ((int(i), float(w)) for i, w in sparse_lexical.items()),
            key=lambda p: p[1],
            reverse=True,
        )
        sparse_indices = [p[0] for p in pairs]
        sparse_values = [p[1] for p in pairs]

        dense_prefetch = models.Prefetch(
            query=dense_vec,
            using=v_name,
            limit=k,
            filter=query_filter,
        )
        sparse_prefetch = models.Prefetch(
            query=models.SparseVector(indices=sparse_indices, values=sparse_values),
            using="text_sparse",
            limit=k,
            filter=query_filter,
        )

        resp = client.query_points(
            collection_name=self.collection_name,
            prefetch=[dense_prefetch, sparse_prefetch],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            query_filter=query_filter,
            limit=k,
            with_payload=True,
        )

        results = (self._format_results(resp.points, source_type="vector (hybrid)"))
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
