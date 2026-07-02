"""Hybrid Qdrant Search component - dense+sparse hybrid retrieval with RRF fusion."""
from __future__ import annotations

from lfx.custom import Component
from lfx.io import BoolInput, HandleInput, IntInput, Output, StrInput
from lfx.schema import Data, DataFrame


class HybridQdrantSearch(Component):
    display_name = "Hybrid Qdrant Search"
    description = "Hybrid dense+sparse vector search against Qdrant clinical_chunks with RRF fusion."
    icon = "search"
    name = "HybridQdrantSearch"

    inputs = [
        HandleInput(
            name="embedding",
            display_name="Embedding Model",
            info="Embeddings handle for query-time dense encoding (BGE-m3 1024-dim).",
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
            info="QueryAnalysis JSON; provides patient_scope and retrieval_plan.vector filter hints.",
            input_types=["Data"],
            required=False,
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

    def search(self) -> DataFrame:
        from qdrant_client import QdrantClient, models

        # Extract query text
        q = self.search_query
        if hasattr(q, "data") and isinstance(q.data, dict):
            # Loop emits Data objects wrapping a row dict with keys: query, type, text
            query_text = str(q.data.get("query") or q.data.get("text") or "")
        elif hasattr(q, "text"):
            query_text = q.text
        elif isinstance(q, str):
            query_text = q
        elif isinstance(q, dict):
            query_text = q.get("text", "")
        else:
            query_text = str(q or "")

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

        # Guard: no analysis data (when analysis is connected) or vector search not requested
        if self.analysis is not None and not raw:
            return DataFrame([])
        retrieval_plan = raw.get("retrieval_plan", {}) or {}
        if isinstance(retrieval_plan, dict) and retrieval_plan.get("vector") is False:
            return DataFrame([])

        # Build filter from analysis hints
        filter_conditions = []
        patient_scope = raw.get("patient_scope")
        if patient_scope:
            filter_conditions.append(
                models.FieldCondition(
                    key="patient_ref_code",
                    match=models.MatchValue(value=str(patient_scope)),
                )
            )
        retrieval_plan = raw.get("retrieval_plan", {}) or {}
        vector_plan = retrieval_plan.get("vector", {}) if isinstance(retrieval_plan, dict) else {}
        if isinstance(vector_plan, dict):
            exam_ref = vector_plan.get("examination_ref_code")
            if exam_ref:
                filter_conditions.append(
                    models.FieldCondition(
                        key="examination_ref_code",
                        match=models.MatchValue(value=str(exam_ref)),
                    )
                )
            chunk_type = vector_plan.get("chunk_type")
            if chunk_type:
                filter_conditions.append(
                    models.FieldCondition(
                        key="chunk_type",
                        match=models.MatchValue(value=str(chunk_type)),
                    )
                )
            date_exam = vector_plan.get("date_of_examination")
            if date_exam:
                filter_conditions.append(
                    models.FieldCondition(
                        key="date",
                        match=models.MatchValue(value=str(date_exam)),
                    )
                )

        query_filter = models.Filter(must=filter_conditions) if filter_conditions else None

        # Lazy heavy imports
        client = QdrantClient(host=self.host, port=int(self.port))

        k = int(self.number_of_results or 10)

        # Dense vector via embeddings handle
        dense_vec = list(self.embedding.embed_query(query_text))

        if not self.hybrid_search:
            # Dense-only fallback (query_points replaces removed search() in qdrant-client 1.15+)
            resp = client.query_points(
                collection_name=self.collection_name,
                query=dense_vec,
                using="text_dense",
                query_filter=query_filter,
                with_payload=True,
                limit=k,
            )
            results = [
                {
                    "text": (point.payload or {}).get("text", ""),
                    "chunk_ref_code": (point.payload or {}).get("chunk_ref_code", ""),
                    "patient_ref_code": (point.payload or {}).get("patient_ref_code", ""),
                    "examination_ref_code": (point.payload or {}).get("examination_ref_code", ""),
                    "chunk_type": (point.payload or {}).get("chunk_type", ""),
                    "source_ref_type": (point.payload or {}).get("source_ref_type", ""),
                    "source_ref_code": (point.payload or {}).get("source_ref_code", ""),
                    "date": (point.payload or {}).get("date", ""),
                    "score": float(point.score or 0.0),
                    "source": "vector",
                }
                for point in resp.points
            ]
            results.sort(key=lambda d: d.get("score", 0.0), reverse=True)
            return DataFrame(results)

        # Hybrid: encode query sparsely via BGE-M3 (singleton + warm-up)
        from FlagEmbedding import BGEM3FlagModel
        import os

        # Ensure HF cache is predictable (default ~/.cache/huggingface)
        os.environ["HF_HUB_CACHE"] = os.path.expanduser("~/.cache/huggingface")

        # Singleton pattern: reuse model instance across queries
        if not hasattr(HybridQdrantSearch, "_sparse_model"):
            print("[HybridQdrantSearch] Loading BGE-M3 sparse model (first run only)...")
            HybridQdrantSearch._sparse_model = BGEM3FlagModel(
                "BAAI/bge-m3", 
                use_fp16=False,  # CPU-friendly; set True if GPU available
                cache_dir=os.environ["HF_HUB_CACHE"]
            )
            # Warm-up with dummy encode
            HybridQdrantSearch._sparse_model.encode(["warmup"], return_sparse=True)
            print("[HybridQdrantSearch] BGE-M3 loaded and warmed up.")
        
        sparse_model = HybridQdrantSearch._sparse_model
        sparse_out = sparse_model.encode([query_text], return_sparse=True)
        lexical = sparse_out.get("lexical_weights", [{}])[0] or {}
        # lexical_weights: dict[token -> weight] -> sorted (idx, val) pairs
        pairs = sorted(((int(i), float(w)) for i, w in lexical.items()), key=lambda p: p[1], reverse=True)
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

        results = []
        for point in resp.points:
            payload = point.payload or {}
            results.append({
                "text": payload.get("text", ""),
                "chunk_ref_code": payload.get("chunk_ref_code", ""),
                "patient_ref_code": payload.get("patient_ref_code", ""),
                "examination_ref_code": payload.get("examination_ref_code", ""),
                "chunk_type": payload.get("chunk_type", ""),
                "source_ref_type": payload.get("source_ref_type", ""),
                "source_ref_code": payload.get("source_ref_code", ""),
                "date": payload.get("date", ""),
                "score": float(point.score or 0.0),
                "source": "vector",
            })

        results.sort(key=lambda d: d.get("score", 0.0), reverse=True)
        return DataFrame(results)