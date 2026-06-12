from __future__ import annotations

from clinical_rag.clients import OpenAIEmbeddingClient
from clinical_rag.config import get_settings

from .base import ThinComponent


class BgeM3Embedder(ThinComponent):
    display_name = "BgeM3Embedder"
    name = "BgeM3Embedder"
    category = "Clinical RAG / Retrieval"

    def run(self, texts: list[str]):
        settings = get_settings()
        return OpenAIEmbeddingClient(settings.embedding_base_url, settings.embedding_api_key, settings.embedding_model).embed_texts(texts)
