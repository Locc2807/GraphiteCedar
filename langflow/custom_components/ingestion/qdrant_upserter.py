from clinical_rag.clients import QdrantClient
from clinical_rag.config import get_settings
from lfx.custom import Component
from lfx.io import DataInput, Output
from lfx.schema import Data


class QdrantClinicalChunksUpserter(Component):
    display_name = "Qdrant Clinical Chunks Upserter"
    description = "Upsert clinical chunks to Qdrant."
    icon = "database"

    inputs = [
        DataInput(name="chunks", display_name="Chunks", info="List of chunks to upsert."),
        DataInput(name="embeddings", display_name="Embeddings", info="List of embeddings."),
    ]

    outputs = [
        Output(display_name="Upsert Report", name="upsert_report", method="upsert"),
    ]

    def upsert(self) -> Data:
        chunks = self.chunks
        if isinstance(chunks, Data):
            chunks = chunks.data.get("chunks")
        embeddings = self.embeddings
        if isinstance(embeddings, Data):
            embeddings = embeddings.data.get("embeddings")
        settings = get_settings()
        client = QdrantClient(settings.qdrant_url, settings.qdrant_collection)
        result = client.upsert_chunks(chunks, embeddings)
        return Data(data={"upsert_report": result})
