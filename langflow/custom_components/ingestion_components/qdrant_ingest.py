"""QdrantIngestComponent — ingests clinical chunks with flat payload schema.

Bypasses Langflow's built-in QdrantVectorStoreComponent (which wraps
``page_content`` + ``metadata`` into payload). Collection creation, point ids
and the flat payload all come from the shared ``config.clients.QdrantClient``
(the same code the in-process ``IngestionService`` uses), so both ingestion
paths write identical points and the retrieval-side
``HybridQdrantSearch._format_results`` can read fields at the top level.
"""
from __future__ import annotations

import logging

from config.clients import QdrantClient as ClinicalQdrant, resolve_qdrant_url
from config.models import ClinicalChunk
from lfx.custom import Component
from lfx.io import HandleInput, IntInput, Output, StrInput
from lfx.schema import Data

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
            info="Optional override. Leave empty to use QDRANT_URL (recommended).",
            value="",
        ),
        StrInput(
            name="port",
            display_name="Qdrant Port",
            info="Optional override, only used together with Qdrant Host.",
            value="",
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
        raw_chunks = self.chunks
        if raw_chunks is None:
            logger.warning("No chunks received, skipping ingest.")
            return 0
        if not isinstance(raw_chunks, list):
            raw_chunks = [raw_chunks]

        chunks: list[ClinicalChunk] = []
        for datum in raw_chunks:
            record = datum.data if isinstance(datum, Data) else datum
            if not isinstance(record, dict) or not (record.get("text") or "").strip():
                continue
            chunks.append(ClinicalChunk.from_record(record))
        if not chunks:
            return 0

        qdrant = ClinicalQdrant(resolve_qdrant_url(self.host, self.port), self.collection_name)
        # health() is "collection exists"; only probe the vector size when we must create it.
        if not qdrant.health():
            qdrant.ensure_collection(len(self.embedding.embed_query("probe")))

        batch = int(self.batch_size or 32)
        ingested = 0
        for start in range(0, len(chunks), batch):
            part = chunks[start : start + batch]
            vectors = self.embedding.embed_documents([chunk.text for chunk in part])
            ingested += qdrant.upsert_chunks(part, vectors)
        return ingested
