"""CLI to enrich Qdrant clinical_chunks with BGE-M3 sparse vectors via FlagEmbedding.

Reads all existing points from Qdrant (payload + dense vectors), computes
SPLADE sparse lexical weights with BGE-M3, and upserts every point with
both text_dense and text_sparse vectors.

Usage:
    python -m ingestion.sparse_enrich [--batch-size 32]

Idempotent: safe to re-run on partially or fully enriched collection.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from typing import Any

from config.config import get_settings
from qdrant_client import QdrantClient as _QdrantClient
from qdrant_client.models import PointStruct, SparseVector

logger = logging.getLogger("sparse_enrich")


def _scroll_all_points(
    client: _QdrantClient, collection: str
) -> list[dict[str, Any]]:
    """Scroll through all points in the collection, returning id + vectors + payload."""
    all_points: list[dict[str, Any]] = []
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection,
            offset=offset,
            limit=256,
            with_vectors=True,
            with_payload=True,
        )
        for p in points:
            all_points.append(
                {
                    "id": p.id,
                    "dense": p.vector["text_dense"] if isinstance(p.vector, dict) else p.vector,
                    "text": p.payload.get("text", ""),
                    "payload": dict(p.payload) if p.payload else {},
                }
            )
        if offset is None:
            break
    return all_points


def _encode_sparse_batch(
    model: Any, texts: list[str], batch_size: int
) -> list[dict[int, float]]:
    """Encode texts with BGE-M3 returning sparse lexical weights per text."""
    all_weights: list[dict[int, float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        output = model.encode(
            batch,
            batch_size=batch_size,
            return_dense=False,
            return_sparse=True,
            max_length=8192,
        )
        all_weights.extend(output["lexical_weights"])
    return all_weights


def main() -> None:
    parser = argparse.ArgumentParser(description="Enrich Qdrant points with BGE-M3 sparse vectors")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for sparse encoding")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="[sparse_enrich] %(message)s",
        stream=sys.stdout,
    )

    settings = get_settings()
    collection = settings.qdrant_collection

    # 1. Verify Qdrant collection
    client = _QdrantClient(url=settings.qdrant_url, timeout=120.0)
    if not client.collection_exists(collection):
        logger.error("Qdrant collection '%s' does not exist. Run init_system first.", collection)
        sys.exit(1)

    info = client.get_collection(collection)
    logger.info("Collection '%s': %d points", collection, info.points_count)

    # 2. Scroll all points
    logger.info("Scrolling all points...")
    t0 = time.monotonic()
    points_data = _scroll_all_points(client, collection)
    logger.info("Loaded %d points in %.1fs", len(points_data), time.monotonic() - t0)

    # 3. Filter out empty texts
    valid = [p for p in points_data if p["text"].strip()]
    skipped = len(points_data) - len(valid)
    if skipped:
        logger.warning("Skipping %d points with empty text", skipped)

    if not valid:
        logger.info("No points to process. Done.")
        return

    # 4. Lazy-import FlagEmbedding so module import doesn't trigger model load
    logger.info("Loading BGE-M3 model...")
    t0 = time.monotonic()
    from FlagEmbedding import BGEM3FlagModel

    model = BGEM3FlagModel(
        os.environ.get("SPARSE_EMBEDDING_MODEL", "BAAI/bge-m3"),
        use_fp16=True,
    )
    logger.info("Model loaded in %.1fs", time.monotonic() - t0)

    # 5. Batch encode sparse vectors
    texts = [p["text"] for p in valid]
    total_batches = (len(texts) + args.batch_size - 1) // args.batch_size
    logger.info("Encoding %d texts in %d batches (batch_size=%d)", len(texts), total_batches, args.batch_size)

    t0 = time.monotonic()
    sparse_weights = _encode_sparse_batch(model, texts, args.batch_size)
    logger.info("Sparse encoding done in %.1fs", time.monotonic() - t0)

    # 6. Batch upsert into Qdrant with both dense + sparse
    logger.info("Upserting %d points to Qdrant...", len(valid))
    t0 = time.monotonic()
    upserted = 0
    for i in range(0, len(valid), args.batch_size):
        batch_valid = valid[i : i + args.batch_size]
        batch_weights = sparse_weights[i : i + args.batch_size]

        qdrant_points = []
        for point_data, weights in zip(batch_valid, batch_weights):
            sparse_vec = SparseVector(
                indices=list(weights.keys()),
                values=list(weights.values()),
            )
            qdrant_points.append(
                PointStruct(
                    id=point_data["id"],
                    vector={
                        "text_dense": point_data["dense"],
                        "text_sparse": sparse_vec,
                    },
                    payload=point_data["payload"],
                )
            )

        try:
            client.upsert(
                collection_name=collection,
                points=qdrant_points,
                wait=True,
            )
            upserted += len(qdrant_points)
            batch_num = (i // args.batch_size) + 1
            logger.info(
                "Batch %d/%d done, %d points (%d total)",
                batch_num,
                total_batches,
                len(qdrant_points),
                upserted,
            )
        except Exception as exc:
            logger.warning("Batch %d failed: %s", (i // args.batch_size) + 1, exc)

    elapsed = time.monotonic() - t0
    logger.info(
        "COMPLETE: %d points enriched in %.1fs (%.1f pts/s)",
        upserted,
        elapsed,
        upserted / elapsed if elapsed > 0 else 0,
    )


if __name__ == "__main__":
    main()
