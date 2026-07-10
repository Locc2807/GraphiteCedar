"""QdrantIngestComponent — ingests clinical chunks with flat payload schema.

Bypasses Langflow's built-in QdrantVectorStoreComponent (which wraps
``page_content`` + ``metadata`` into payload), writing flat payload
matching ``build_qdrant_payload`` so that the retrieval-side
``HybridQdrantSearch._format_results`` can read fields at the top level.
"""
from __future__ import annotations

import logging

from lfx.custom import Component
from lfx.io import HandleInput, IntInput, Output, StrInput
from lfx.schema import Data
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct

logger = logging.getLogger(__name__)


class QdrantIngestComponent(Component):
    display_name = "Qdrant Ingest"
    description = (
        "Ingests flat-keyed clinical chunks into Qdrant with a flat payload "
        "(text, chunk_ref_code, patient_ref_code, …) so the retrieval pipeline "
        "can read fields directly."
    )
    icon = "Qdrant"
    name = "QdrantIngestComponent"

    inputs = [
        HandleInput(
            name="chunks",
            display_name="Chunks",
            info="List[Data] from Chunk Builder (flat fields: text, chunk_ref_code, …).",
            input_types=["Data"],
            required=True,
        ),
        HandleInput(
            name="embedding",
            display_name="Embedding Model",
            info="Embeddings handle for creating dense vectors.",
            input_types=["Embeddings"],
            required=True,
        ),
        StrInput(
            name="collection_name",
            display_name="Collection Name",
            value="clinical_chunks",
            required=True,
        ),
        StrInput(
            name="host",
            display_name="Qdrant Host",
            value="qdrant",
            required=True,
        ),
        StrInput(
            name="port",
            display_name="Qdrant Port",
            value="6333",
            required=True,
        ),
        IntInput(
            name="batch_size",
            display_name="Batch Size",
            value=32,
            advanced=True,
        ),
    ]

    outputs = [
        Output(display_name="Ingested Count", name="ingested_count", method="ingest"),
    ]

    def ingest(self) -> int:
        client = QdrantClient(host=self.host, port=int(self.port))
        collection = self.collection_name
        batch = int(self.batch_size or 32)

        # Ensure collection exists
        if not client.collection_exists(collection):
            # Probe dimension with a dummy embedding
            test_emb = self.embedding.embed_query("probe")
            vector_size = len(test_emb)
            
            from qdrant_client import models
            client.create_collection(
                collection_name=collection,
                vectors_config={
                    "text_dense": models.VectorParams(
                        size=vector_size, distance=models.Distance.COSINE
                    ),
                },
                sparse_vectors_config={
                    "text_sparse": models.SparseVectorParams(),
                },
            )
            # Create payload indexes matching our keys
            for field in ["tenant_id", "patient_ref_code", "examination_ref_code", 
                          "chunk_ref_code", "chunk_type", "source_ref_type", 
                          "source_ref_code", "date"]:
                field_type = models.PayloadSchemaType.DATETIME if field == "date" else models.PayloadSchemaType.KEYWORD
                client.create_payload_index(
                    collection_name=collection,
                    field_name=field,
                    field_schema=field_type,
                )
            logger.info("Created collection %s with vector size %d", collection, vector_size)

        # Flatten list-of-list into single list
        raw_chunks = self.chunks
        if raw_chunks is None:
            logger.warning("No chunks received, skipping ingest.")
            return 0
        if not isinstance(raw_chunks, list):
            raw_chunks = [raw_chunks]

        # Partition into batches
        points: list[PointStruct] = []
        texts: list[str] = []

        for datum in raw_chunks:
            data_dict = datum.data if isinstance(datum, Data) else datum
            if not isinstance(data_dict, dict):
                continue

            text = data_dict.get("text") or ""
            if not text.strip():
                continue

            texts.append(text)
            # Build flat payload matching build_qdrant_payload schema
            payload = {
                "tenant_id": data_dict.get("tenant_id", "default"),
                "patient_ref_code": data_dict.get("patient_ref_code", ""),
                "examination_ref_code": data_dict.get("examination_ref_code", ""),
                "chunk_ref_code": data_dict.get("chunk_ref_code", ""),
                "chunk_type": data_dict.get("chunk_type", ""),
                "source_ref_type": data_dict.get("source_ref_type", ""),
                "source_ref_code": data_dict.get("source_ref_code", ""),
                "parent_ref_code": data_dict.get("parent_ref_code", ""),
                "date": data_dict.get("date", ""),
                "text": text,
            }

            # Deterministic point ID
            tenant_id = payload["tenant_id"]
            chunk_ref = payload["chunk_ref_code"]
            import uuid
            point_id = str(
                uuid.uuid5(
                    uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8"),
                    f"{tenant_id}:{chunk_ref}",
                )
            )
            points.append(PointStruct(id=point_id, vector={}, payload=payload))

            # Flush batch
            if len(points) >= batch:
                self._embed_and_upsert(client, collection, points, texts)
                points.clear()
                texts.clear()

        # Flush remainder
        if points:
            self._embed_and_upsert(client, collection, points, texts)

        return len(raw_chunks)

    # ------------------------------------------------------------------
    def _embed_and_upsert(
        self,
        client: QdrantClient,
        collection: str,
        points: list[PointStruct],
        texts: list[str],
    ) -> None:
        """Embed texts, attach dense vectors to points, and upsert."""
        embeddings = self.embedding.embed_documents(texts)
        for pt, vec in zip(points, embeddings):
            pt.vector = {"text_dense": list(vec)}

        client.upsert(collection_name=collection, points=points, wait=True)
