from __future__ import annotations

from clinical_rag.clients import OpenAIEmbeddingClient
from clinical_rag.config import get_settings

try:
    from ..base import DataInput, Output, StrInput, ThinComponent
except ImportError:
    from base import DataInput, Output, StrInput, ThinComponent


class BgeM3Embedder(ThinComponent):
    display_name = "BGE-M3 Embedder"
    name = "BgeM3Embedder"
    description = (
        "Call OpenAI-compatible embedding endpoint or local service configured by env."
    )
    icon = "cpu"
    category = "Clinical RAG / Embedding"
    inputs = [
        DataInput(name="texts", display_name="Texts", info="List of texts to embed."),
        StrInput(
            name="mode",
            display_name="Mode",
            info="dense, sparse, or both.",
            value="dense",
            required=False,
        ),
    ]
    outputs = [Output(display_name="Embeddings", name="embeddings", method="run")]

    def run(self, texts, mode="dense"):
        settings = get_settings()
        client = OpenAIEmbeddingClient(
            settings.embedding_base_url,
            settings.embedding_api_key,
            settings.embedding_model,
        )
        return client.embed_texts(texts)
