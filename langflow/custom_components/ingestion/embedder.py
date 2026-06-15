from __future__ import annotations

try:
    from clinical_rag.clients import OpenAIEmbeddingClient
    from clinical_rag.config import get_settings

    _HAS_CLINICAL_RAG = True
except Exception:
    _HAS_CLINICAL_RAG = False

try:
    from lfx.custom import Component
    from lfx.io import DataInput, Output, StrInput
except Exception:
    Component = object

    class _Stub:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    DataInput = _Stub
    Output = _Stub
    StrInput = _Stub


def _unwrap(value):
    if hasattr(value, "data") and isinstance(value.data, dict):
        if "value" in value.data:
            return value.data["value"]
    return value


class BgeM3Embedder(Component):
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

    def run(self):
        if not _HAS_CLINICAL_RAG:
            msg = "clinical_rag package not available"
            raise ImportError(msg)
        texts = _unwrap(self.texts)
        mode = getattr(self, "mode", None) or "dense"
        settings = get_settings()
        client = OpenAIEmbeddingClient(
            settings.embedding_base_url,
            settings.embedding_api_key,
            settings.embedding_model,
        )
        embeddings = client.embed_texts(texts, mode=mode)
        self.status = f"Embedded {len(texts)} texts"
        return embeddings
