from clinical_rag.clients import EmbeddingClient
from clinical_rag.config import get_settings
from lfx.custom import Component
from lfx.io import DataInput, Output, StrInput
from lfx.schema import Data


class BgeM3Embedder(Component):
    display_name = "BGE-M3 Embedder"
    description = "Generate embeddings using BGE-M3 model."
    icon = "cpu"

    inputs = [
        DataInput(name="texts", display_name="Texts", info="List of texts to embed."),
        StrInput(name="model_name", display_name="Model Name", info="Model name.", value="BAAI/bge-m3", required=False),
    ]

    outputs = [
        Output(display_name="Embeddings", name="embeddings", method="embed"),
    ]

    def embed(self) -> Data:
        texts = self.texts
        if isinstance(texts, Data):
            texts = texts.data.get("texts") or texts.data.get("chunks")
        settings = get_settings()
        client = EmbeddingClient(settings.embedding_base_url, settings.embedding_api_key, settings.embedding_model)
        embeddings = client.embed_texts(texts)
        return Data(data={"embeddings": embeddings})
