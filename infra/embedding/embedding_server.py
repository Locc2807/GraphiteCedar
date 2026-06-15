from __future__ import annotations

import hashlib
import os
from typing import Any

from fastapi import FastAPI, Request
from pydantic import BaseModel

app = FastAPI(title="Test Embedding Server")

DEFAULT_DIMENSION = int(os.getenv("EMBEDDING_DIMENSION", "768"))


class EmbeddingRequest(BaseModel):
    model: str = "test-model"
    input: str | list[str]


@app.get("/v1/models")
def list_models() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {
                "id": "BAAI/bge-m3",
                "object": "model",
                "owned_by": "test",
            }
        ],
    }


@app.post("/v1/embeddings")
def embed(req: EmbeddingRequest) -> dict[str, Any]:
    texts = req.input if isinstance(req.input, list) else [req.input]
    vectors = []
    for text in texts:
        # Deterministic vector based on text hash; not semantically meaningful,
        # but stable and sufficient for testing ingestion / duplicate handling.
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        vector = []
        for i in range(DEFAULT_DIMENSION):
            byte = digest[i % len(digest)]
            # Map to [-1, 1]
            value = (byte / 255.0) * 2 - 1
            vector.append(float(value))
        # Normalize to unit length so cosine distance behaves predictably.
        norm = sum(v * v for v in vector) ** 0.5
        if norm > 0:
            vector = [v / norm for v in vector]
        vectors.append(vector)

    data = [
        {"object": "embedding", "embedding": vector, "index": i}
        for i, vector in enumerate(vectors)
    ]
    return {
        "object": "list",
        "data": data,
        "model": req.model,
        "usage": {"prompt_tokens": sum(len(t.split()) for t in texts), "total_tokens": 0},
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=20218)
