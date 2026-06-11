"""Qdrant upserter: persist embedded clinical chunks to Qdrant.

Thin Langflow wrapper around `config.clients.QdrantClient.ensure_collection`
and `config.clients.QdrantClient.upsert_chunks`.
"""
from __future__ import annotations

import logging

from config.clients import QdrantClient
from config.config import get_settings
from lfx.custom import Component
from lfx.io import DataInput, Output
from lfx.schema import Data

logger = logging.getLogger(__name__)


class QdrantUpserter(Component):
    display_name = "Qdrant Upserter"
    description = "Ensure the Qdrant collection exists and upsert embedded clinical chunks."
    icon = "database"

    inputs = [
        DataInput(
            name="embedded_chunks",
            display_name="Embedded Chunks",
            info="Data containing chunks and embeddings from Clinical Embedder.",
        ),
    ]

    outputs = [
        Output(
            display_name="Upsert Result",
            name="upsert_result",
            method="upsert",
        ),
    ]

    def upsert(self) -> Data:
        payload = self.embedded_chunks
        if isinstance(payload, Data):
            chunks = payload.data.get("chunks")
            embeddings = payload.data.get("embeddings")
        else:
            chunks = payload.get("chunks") if isinstance(payload, dict) else None
            embeddings = payload.get("embeddings") if isinstance(payload, dict) else None

        if not chunks or not embeddings:
            logger.warning("Qdrant upserter received empty chunks or embeddings.")
            return Data(data={"upserted": 0, "warning": "empty input"})

        if len(chunks) != len(embeddings):
            logger.warning(
                "Qdrant upserter: chunks (%d) and embeddings (%d) length mismatch.",
                len(chunks),
                len(embeddings),
            )
            return Data(data={"upserted": 0, "error": "length mismatch"})

        settings = get_settings()
        client = QdrantClient(settings.qdrant_url, settings.qdrant_collection)

        try:
            vector_size = len(embeddings[0]) if embeddings else settings.embedding_dimension
            client.ensure_collection(vector_size=vector_size)
        except Exception as exc:
            logger.exception("Qdrant ensure_collection failed")
            return Data(data={"upserted": 0, "error": f"ensure_collection: {exc}"})

        try:
            client.upsert_chunks(chunks, embeddings)
        except Exception as exc:
            logger.exception("Qdrant upsert_chunks failed")
            return Data(data={"upserted": 0, "error": f"upsert_chunks: {exc}"})

        return Data(data={"upserted": len(chunks), "collection": settings.qdrant_collection})