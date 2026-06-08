from __future__ import annotations

from .models import ClinicalChunk, RankedClinicalChunk


class InMemoryChunkStore:
    def __init__(self, chunks: list[ClinicalChunk]):
        self._chunks = {chunk.chunk_ref_code: chunk for chunk in chunks}

    def get_chunk(self, chunk_ref_code: str) -> ClinicalChunk:
        return self._chunks[chunk_ref_code]


def fetch_chunks_for_candidates(
    candidates: list[dict[str, object]], store: InMemoryChunkStore
) -> list[RankedClinicalChunk]:
    fetched: list[RankedClinicalChunk] = []
    for candidate in candidates:
        chunk_ref = str(candidate["chunk_ref_code"])
        chunk = store.get_chunk(chunk_ref)
        fetched.append(
            RankedClinicalChunk(
                chunk_ref_code=chunk.chunk_ref_code,
                text_for_llm=chunk.text_for_llm,
                metadata={
                    "patient_ref_code": chunk.patient_ref_code,
                    "chunk_type": chunk.chunk_type,
                },
                score=float(candidate.get("score", 0.0)),
            )
        )
    return fetched
