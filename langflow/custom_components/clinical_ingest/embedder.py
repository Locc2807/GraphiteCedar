"""Clinical embedder: generate embeddings for clinical chunks.

Thin Langflow wrapper around `config.clients.EmbeddingClient.embed_texts`.
Returns Data containing both the original chunks and their embeddings so the
Qdrant upserter can consume a single payload.
"""
from __future__ import annotations

import logging

from config.clients import EmbeddingClient
from config.config import get_settings
from lfx.custom import Component
from lfx.io import DataInput, Output
from lfx.schema import Data

logger = logging.getLogger(__name__)


class ClinicalEmbedder(Component):
    display_name = "Clinical Embedder"
    description = "Generate embeddings for clinical chunks using the configured embedding model."
    icon = "cpu"

    inputs = [
        DataInput(
            name="chunks",
            display_name="Chunks",
            info="Clinical chunks from Clinical Chunk Builder.",
        ),
    ]

    outputs = [
        Output(
            display_name="Embedded Chunks",
            name="embedded_chunks",
            method="embed",
        ),
    ]

    def embed(self) -> Data:
        chunks = self.chunks
        if isinstance(chunks, Data):
            chunks = chunks.data.get("chunks")
        if not chunks:
            logger.warning("Embedder received no chunks.")
            return Data(data={"chunks": [], "embeddings": []})

        texts = [getattr(chunk, "text_for_embedding", "") or "" for chunk in chunks]

        settings = get_settings()
        client = EmbeddingClient(
            settings.embedding_base_url,
            settings.embedding_api_key,
            settings.embedding_model,
        )

        try:
            embeddings = client.embed_texts(texts)
        except Exception as exc:
            logger.exception("embed_texts failed")
            return Data(data={"chunks": chunks, "embeddings": [], "error": str(exc)})

        return Data(data={"chunks": chunks, "embeddings": embeddings})