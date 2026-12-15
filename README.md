# Healthcare Graph RAG Project Spec

This package is a build specification for a production-oriented but intentionally simple clinical Graph RAG system.

Core decisions:

- FastAPI is the API/upload gateway.
- PostgreSQL is the source of truth.
- Qdrant stores only minimal retrieval metadata in one collection: `clinical_chunks`.
- Neo4j stores clinical relationships, timelines, observations, prescriptions, and dynamic personalization memory as `FactNode`.
- Langflow hosts custom components for ingestion, retrieval, routing, reranking, prompt selection, and memory extraction.
- Tests must be written from this spec before implementation code is written.

Read order for implementation agents:

1. `IMPLEMENTATION_CONTRACT.md`
2. `PROJECT_SPEC.md`
3. `schemas/postgres_schema.sql`
4. `schemas/neo4j_constraints.cypher`
5. `schemas/qdrant_collection_schema.json`
6. `schemas/chunk_contracts.yaml`
7. `langflow/component_io_contracts.yaml`
8. `tests/TEST_SPEC.md`
9. `docker-compose.yml` and `.env.example`

The implementation must not use mock data in place of real parsing, real persistence, real component outputs, or real tests.

## Run Locally

1. Optional: copy `.env.example` to `.env` and adjust model endpoints/API keys.
2. Start the platform:

```bash
docker compose up --build
```

The API is published on `http://localhost:8000`. Langflow is published on `http://127.0.0.1:17860`.

Health checks:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/ready
```

Initialize Qdrant/Neo4j explicitly when needed:

```bash
docker compose run --rm api python -m clinical_rag.init_system
```

This command applies `schemas/postgres_schema.sql`, creates Neo4j constraints, detects embedding dimensions from the configured embedding service, and creates Qdrant collection `clinical_chunks`.

## Authentication

Every route except `/health`, `/ready` and `/startup-error` requires an API key:

```bash
# .env
API_KEYS=<comma-separated keys>     # python -c "import secrets;print(secrets.token_urlsafe(32))"
curl -H "X-API-Key: <key>" http://localhost:8000/api/v1/flows
```

With no `API_KEYS` the protected routes return `503` (fail closed). For local development only, `API_AUTH_DISABLED=true` turns authentication off. Keys identify the caller; they do not restrict which patients a caller may query.

## Upload And Ingest

Upload one real clinical JSON file:

```bash
curl -H "X-API-Key: $API_KEY" -F "file=@examinations/DR180001474.json" http://localhost:8000/api/v1/files/upload
```

Ingest the configured directory:

```bash
curl -X POST -H "X-API-Key: $API_KEY" http://localhost:8000/api/v1/files/ingest-directory
```

Or run the CLI inside the API container:

```bash
docker compose run --rm api python -m clinical_rag.ingest_directory /app/examinations
```

Ingestion requires the OpenAI-compatible embedding endpoint configured by `EMBEDDING_BASE_URL` and `EMBEDDING_MODEL`. If the model service is unavailable, ingestion fails with an explicit error rather than silently creating fake vectors.

## Langflow Mode

Custom components are mounted from `langflow/custom_components` into the Langflow container. They are grouped by mental model, for example `Clinical RAG / Ingestion`, `Clinical RAG / Retrieval`, `Clinical RAG / Query`, `Clinical RAG / Generation`, and `Clinical RAG / Memory`.

FastAPI can call Langflow flows when enabled:

```env
LANGFLOW_USE_FLOW_FOR_CHAT=true
LANGFLOW_CHAT_FLOW_ID=<flow_id>
LANGFLOW_USE_FLOW_FOR_INGEST=true
LANGFLOW_INGEST_FLOW_ID=<flow_id>
```

If a flow mode is enabled without the corresponding flow id, the API returns a clear configuration error.

## Query API

```bash
curl -X POST http://localhost:8000/api/v1/chat/query \
  -H "Content-Type: application/json" -H "X-API-Key: $API_KEY" \
  -d '{"patient_ref_code":"DR180001474","query":"Tóm tắt tình trạng bệnh gan"}'
```

Internal query mode routes through structured retrieval, fetches full chunk text from PostgreSQL by `chunk_ref_code`, separates personalization memory from clinical evidence, and never reads full clinical text from Qdrant payload.
