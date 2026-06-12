from __future__ import annotations

from .base import ThinComponent


class PostgresRawFileWriter(ThinComponent):
    display_name = "PostgresRawFileWriter"
    name = "PostgresRawFileWriter"
    category = "Clinical RAG / Ingestion"

    def run(self, repository, **kwargs):
        return repository.save_raw_file(**kwargs)


class PostgresClinicalUpserter(ThinComponent):
    display_name = "PostgresClinicalUpserter"
    name = "PostgresClinicalUpserter"
    category = "Clinical RAG / Ingestion"

    def run(self, repository, normalized_bundle, file_ref_code: str):
        return repository.upsert_normalized_bundle(normalized_bundle, file_ref_code)


class PostgresChunkFetcher(ThinComponent):
    display_name = "PostgresChunkFetcher"
    name = "PostgresChunkFetcher"
    category = "Clinical RAG / Retrieval"

    def run(self, repository, chunk_ref_codes: list[str]):
        return repository.fetch_chunks(chunk_ref_codes)
