from clinical_rag.postgres_repo import PostgresRepository
from clinical_rag.config import get_settings
from lfx.custom import Component
from lfx.io import DataInput, Output, StrInput
from lfx.schema import Data


class PostgresRawFileWriter(Component):
    display_name = "Postgres Raw File Writer"
    description = "Write raw file to PostgreSQL."
    icon = "database"

    inputs = [
        DataInput(name="file_content", display_name="File Content", info="Raw file content."),
        StrInput(name="filename", display_name="Filename", info="Original filename."),
    ]

    outputs = [
        Output(display_name="File Ref Code", name="file_ref_code", method="write"),
    ]

    def write(self) -> Data:
        content = self.file_content
        if isinstance(content, Data):
            content = content.data.get("file_content")
        settings = get_settings()
        repo = PostgresRepository(settings.postgres_dsn)
        result = repo.save_raw_file(content, self.filename)
        return Data(data={"file_ref_code": result})


class PostgresClinicalUpserter(Component):
    display_name = "Postgres Clinical Upserter"
    description = "Upsert clinical data to PostgreSQL."
    icon = "database"

    inputs = [
        DataInput(name="normalized_bundle", display_name="Normalized Bundle", info="Normalized clinical bundle."),
        StrInput(name="file_ref_code", display_name="File Ref Code", info="File reference code."),
    ]

    outputs = [
        Output(display_name="Upsert Report", name="upsert_report", method="upsert"),
    ]

    def upsert(self) -> Data:
        bundle = self.normalized_bundle
        if isinstance(bundle, Data):
            bundle = bundle.data.get("normalized_bundle")
        settings = get_settings()
        repo = PostgresRepository(settings.postgres_dsn)
        result = repo.upsert_normalized_bundle(bundle, self.file_ref_code)
        return Data(data={"upsert_report": result})


class PostgresChunkFetcher(Component):
    display_name = "Postgres Chunk Fetcher"
    description = "Fetch chunks from PostgreSQL."
    icon = "database"

    inputs = [
        DataInput(name="chunk_ref_codes", display_name="Chunk Ref Codes", info="List of chunk reference codes."),
    ]

    outputs = [
        Output(display_name="Chunks", name="chunks", method="fetch"),
    ]

    def fetch(self) -> Data:
        codes = self.chunk_ref_codes
        if isinstance(codes, Data):
            codes = codes.data.get("chunk_ref_codes")
        settings = get_settings()
        repo = PostgresRepository(settings.postgres_dsn)
        chunks = repo.fetch_chunks(codes)
        return Data(data={"chunks": chunks})
