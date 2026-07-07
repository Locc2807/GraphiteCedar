"""Hybrid Qdrant Search component - dense+sparse hybrid retrieval with RRF fusion."""

from __future__ import annotations

import functools

from lfx.custom import Component
from lfx.io import BoolInput, HandleInput, IntInput, Output, StrInput
from lfx.schema import Data, DataFrame
from lfx.log.logger import logger


@functools.lru_cache(maxsize=256)
def _encode_query(query_text: str, sparse_only: bool = False) -> tuple:
    """Cache query encoding results — same text in same session skips re-encode.

    Returns (dense_vec_list_or_None, sparse_lexical_or_None).
    We store as tuple for hashability.
    """
    model = HybridQdrantSearch._get_bge_m3_model()
    result = model.encode(
        [query_text],
        return_dense=not sparse_only,
        return_sparse=True,
    )
    dense = result["dense_vecs"][0].tolist() if not sparse_only else None
    sparse = result.get("lexical_weights", [{}])[0] or {}
    return (dense, sparse)


class HybridQdrantSearch(Component):
    display_name = "Hybrid Qdrant Search"
    description = "Hybrid dense+sparse vector search against Qdrant clinical_chunks with RRF fusion."
    icon = "search"
    name = "HybridQdrantSearch"

    inputs = [
        HandleInput(
            name="embedding",
            display_name="Embedding Model",
            info="Embeddings handle for query-time dense encoding. If left empty, defaults to BGE-m3.",
            input_types=["Embeddings"],
            required=False,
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

    @classmethod
    def _get_bge_m3_model(cls):
        """Singleton helper to load BGE-M3 only once and only when needed.

        Environment knobs (all optional):
          EMBEDDING_USE_FP16   (default: "true")
          EMBEDDING_DEVICE     (default: "cpu")
          EMBEDDING_MAX_LENGTH (default: "512")
        """
        from FlagEmbedding import BGEM3FlagModel
        import os

        # Ensure HF cache is predictable
        os.environ["HF_HUB_CACHE"] = os.path.expanduser("~/.cache/huggingface")

        if not hasattr(cls, "_sparse_model"):
            use_fp16 = os.environ.get("EMBEDDING_USE_FP16", "true").lower() in ("true", "1", "yes")
            device = os.environ.get("EMBEDDING_DEVICE", "cpu")
            max_length = int(os.environ.get("EMBEDDING_MAX_LENGTH", "512"))

            logger.info(
                "[HybridQdrantSearch] Loading BGE-M3 (use_fp16=%s, device=%s, max_length=%s)...",
                use_fp16, device, max_length,
            )
            cls._sparse_model = BGEM3FlagModel(
                "BAAI/bge-m3",
                use_fp16=use_fp16,
                device=device,
                cache_dir=os.environ["HF_HUB_CACHE"],
            )
            # Warm-up with dummy encode (both dense and sparse to warm up all sub-modules)
            cls._sparse_model.encode(["warmup"], return_dense=True, return_sparse=True)
            logger.info("[HybridQdrantSearch] BGE-M3 loaded and warmed up.")

        return cls._sparse_model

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

        # Safeguard: Prevent empty queries from crashing the Embedding API
        if not query_text.strip():
            logger.warning(
                "Search query is empty! Falling back to dummy string to prevent API crash."
            )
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

        # Guard: analysis connected but no data received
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

        query_filter = (
            models.Filter(must=filter_conditions) if filter_conditions else None
        )

        cls_type = type(self)
        if not hasattr(cls_type, "_qclient") or cls_type._qclient is None:
            cls_type._qclient = QdrantClient(host=self.host, port=int(self.port), prefer_grpc=True)
        client = cls_type._qclient
        k = int(self.number_of_results or 10)

        # Generate vectors
        dense_vec = None
        sparse_lexical = None

        if hasattr(self, "embedding") and self.embedding is not None:
            # External embedding provided -> Use it for Dense
            dense_vec = list(self.embedding.embed_query(query_text))

            if self.hybrid_search:
                # Need Sparse -> Use cached BGE-M3 just for sparse
                _, sparse_lexical = _encode_query(query_text, sparse_only=True)
        else:
            # No external embedding -> Fallback to BGE-M3 for everything (cached)
            if self.hybrid_search:
                dense_vec, sparse_lexical = _encode_query(query_text, sparse_only=False)
            else:
                dense_vec, _ = _encode_query(query_text, sparse_only=True)
        
        # Qdrant search
        if not self.hybrid_search:
            # Dense-only search
            resp = client.query_points(
                collection_name=self.collection_name,
                query=dense_vec,
                using="text_dense",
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
            using="text_dense",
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
            limit=k,
            with_payload=True,
        )

        results = self._format_results(resp.points, source_type="vector (hybrid)")
        return DataFrame(results)

    def _format_results(self, points, source_type: str) -> list[dict]:
        """Helper to format Qdrant points into standard result dicts."""
        results = []
        for point in points:
            payload = point.payload or {}
            results.append(
                {
                    "text": payload.get("text", ""),
                    "chunk_ref_code": payload.get("chunk_ref_code", ""),
                    "patient_ref_code": payload.get("patient_ref_code", ""),
                    "examination_ref_code": payload.get("examination_ref_code", ""),
                    "chunk_type": payload.get("chunk_type", ""),
                    "source_ref_type": payload.get("source_ref_type", ""),
                    "source_ref_code": payload.get("source_ref_code", ""),
                    "date": payload.get("date", ""),
                    "score": float(point.score or 0.0),
                    "source": source_type,
                }
            )
        results.sort(key=lambda d: d.get("score", 0.0), reverse=True)
        return results
