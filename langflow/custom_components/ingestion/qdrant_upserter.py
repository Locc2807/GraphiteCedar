from __future__ import annotations

from clinical_rag.config import get_settings
from clinical_rag.clients import QdrantClient

try:
    from ..base import DataInput, Output, ThinComponent
except ImportError:
    from base import DataInput, Output, ThinComponent


class QdrantClinicalChunksUpserter(ThinComponent):
    display_name = "Qdrant Clinical Chunks Upserter"
    name = "QdrantClinicalChunksUpserter"
    description = "Upsert collection clinical_chunks with minimal payload."
    icon = "cloud"
    category = "Clinical RAG / Ingestion"
    inputs = [
        DataInput(
            name="chunks", display_name="Chunks", info="List of clinical chunks."
        ),
        DataInput(
            name="embeddings",
            display_name="Embeddings",
            info="List of embedding vectors.",
        ),
    ]
    outputs = [
        Output(
            display_name="Qdrant Upsert Report",
            name="qdrant_upsert_report",
            method="run",
        )
    ]

    def run(self, chunks, embeddings):
        settings = get_settings()
        qdrant_client = QdrantClient(settings.qdrant_url, settings.qdrant_collection)
        if chunks and embeddings:
            qdrant_client.ensure_collection(len(embeddings[0]))
            qdrant_client.upsert_chunks(chunks, embeddings)
        return {"upserted": len(chunks) if chunks else 0}
