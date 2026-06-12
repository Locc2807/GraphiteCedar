from __future__ import annotations

from .base import ThinComponent


class QdrantClinicalChunksUpserter(ThinComponent):
    display_name = "QdrantClinicalChunksUpserter"
    name = "QdrantClinicalChunksUpserter"
    category = "Clinical RAG / Ingestion"

    def run(self, qdrant_client, chunks, embeddings):
        if chunks:
            qdrant_client.ensure_collection(len(embeddings[0]))
        return qdrant_client.upsert_chunks(chunks, embeddings)
