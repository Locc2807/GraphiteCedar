"""LocalEmbeddings — OpenAI-compatible embeddings pointing to the local Infinity server."""
from __future__ import annotations

from lfx.base.embeddings.model import LCEmbeddingsModel
from lfx.field_typing import Embeddings
from lfx.io import MessageTextInput, SecretStrInput


class LocalEmbeddingsComponent(LCEmbeddingsModel):
    display_name = "Local Embeddings"
    description = "OpenAI-compatible embeddings for local Infinity server (e.g. BAAI/bge-m3)."
    icon = "cpu"
    name = "LocalEmbeddingsComponent"

    inputs = [
        MessageTextInput(
            name="base_url",
            display_name="Base URL",
            info="Base URL of the local embedding server (OpenAI-compatible).",
            value="http://host.docker.internal:20218/v1",
            required=True,
        ),
        SecretStrInput(
            name="api_key",
            display_name="API Key",
            info="API key (use 'placeholder' for local servers that don't require auth).",
            value="placeholder",
            required=False,
        ),
        MessageTextInput(
            name="model",
            display_name="Model Name",
            info="Embedding model name served by the local server.",
            value="BAAI/bge-m3",
            required=True,
        ),
    ]

    def build_embeddings(self) -> Embeddings:
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=self.model,
            base_url=self.base_url,
            api_key=self.api_key or "placeholder",
            tiktoken_enabled=False,
            check_embedding_ctx_length=False,
        )
