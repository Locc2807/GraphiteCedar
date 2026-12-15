# Healthcare Graph RAG

A clinical Graph RAG system: patient examination JSON files are ingested into PostgreSQL, Qdrant and Neo4j, and questions about a patient are answered through a Langflow chat flow that retrieves from all three.

## Architecture

| Component | Role |
|---|---|
| **FastAPI** (`src/app`) | API gateway: file upload/ingest, chat endpoint, proxy to Langflow flows, health checks. |
| **PostgreSQL** | Source of truth: patients, examinations, lab panels/items, prescriptions, image reports, raw artifacts, ingestion runs, personalization memory (`memory_profile`, `memory_clinical`), chat sessions, knowledge registry. |
| **Qdrant** | One collection, `clinical_chunks`, with dense + sparse (BGE-M3) vectors. Chunk text lives in the Qdrant payload; there is no chunk table in PostgreSQL. |
| **Neo4j** | Patient graph (Patient, Examination, LabPanel/LabResult, Prescription/Medication, ImagingReport) and a medical knowledge graph (Drug, Disease, Symptom, LabMarker, Guideline). Personalization memory is **not** stored here. |
| **Langflow** | Hosts the custom components in `langflow/custom_components` (`ingestion_components`, `query_components`, `knowledge`, `memory`, `prompt`) and the chat flow. |

Query path: Query Analyzer (SLM) -> SQL / Graph / hybrid Qdrant / Memory retrievers -> fusion -> Prompt Builder (base prompt + intent prompt from `prompts/`) -> LLM -> Safety Validator (fails closed: an answer that cannot be verified is withheld).

Ingestion path: parse -> normalize -> PostgreSQL -> chunks -> Neo4j projection -> embeddings -> Qdrant -> entity detection.

Qdrant endpoint: `QDRANT_URL` (default `http://qdrant:6333`) is the single source of truth for the API, `init_system`, ingestion and the Langflow components; the components' Host/Port inputs are optional overrides and are empty by default. Langflow's hybrid search uses HTTP unless `QDRANT_PREFER_GRPC=true` (gRPC port 6334). The `qdrant` Compose service has an HTTP healthcheck, and `api` waits for it.

### Where to read more

When sources disagree, trust executable code and config first, then the schema files, then prose docs (see `AGENTS.md`).

- `schemas/system_architecture.md`, `schemas/architecture.md`: design notes
- `schemas/postgresql_schema.sql`, `schemas/neo4j_schema.cypher`, `schemas/qdrant_schema.yaml`, `schemas/clinical_json_schema.json`, `schemas/ingestion_flow_spec.yaml`: data contracts
- `docs/INGESTION_FLOW_DIAGRAM.md`, `docs/QUERY_FLOW_DIAGRAM.md`: flow diagrams
- `.env.example` and `docker-compose.yml`: configuration
- `AGENTS.md`: instructions for coding agents

## Run Locally

1. Copy `.env.example` to `.env` and adjust model endpoints and API keys.
2. Start the data stores and initialize them:

```bash
docker compose up -d postgres qdrant neo4j
docker compose run --rm api python -m ingestion.init_system
```

The init command is idempotent. It applies `schemas/postgresql_schema.sql`, creates the Neo4j constraints from `schemas/neo4j_schema.cypher`, probes the embedding service for its vector size (falling back to `EMBEDDING_DIMENSION`), and creates the Qdrant collection `clinical_chunks`. To drop and recreate that collection (for example after changing the embedding model), pass the flag explicitly, because Compose does not forward it: `docker compose run --rm -e FORCE_RECREATE_COLLECTION=true api python -m ingestion.init_system`.

3. Start everything:

```bash
docker compose up -d --build
```

The API is published on `http://localhost:8000` and Langflow on `http://127.0.0.1:17860`.

Health checks:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/ready
```

## Authentication

Every route except `/health`, `/ready` and `/startup-error` requires an API key:

```bash
# .env
API_KEYS=<comma-separated keys>     # python -c "import secrets;print(secrets.token_urlsafe(32))"
curl -H "X-API-Key: <key>" http://localhost:8000/api/v1/flows
```

With no `API_KEYS` the protected routes return `503` (fail closed). For local development only, `API_AUTH_DISABLED=true` turns authentication off. Keys identify the caller; they do not restrict which patients a caller may query.

## Upload And Ingest

Upload one clinical JSON file:

```bash
curl -H "X-API-Key: $API_KEY" -F "file=@examinations/DR180001474.json" http://localhost:8000/api/v1/files/upload
```

Ingest the configured directory (`EXAMINATIONS_DIR`, `/app/examinations` in the container):

```bash
curl -X POST -H "X-API-Key: $API_KEY" http://localhost:8000/api/v1/files/ingest-directory
```

Or run the CLI inside the API container:

```bash
docker compose run --rm api python -m ingestion.ingest_directory /app/examinations
```

`examinations/` is git-ignored and copied into the API image at build time, so rebuild the image after adding files there.

PostgreSQL is written first and is always preserved. The Neo4j, Qdrant and entity-detection steps are non-fatal: if one fails (for example the embedding service is down), the run is marked `partial` (not `succeeded`), the failed steps are listed in `counters.failed_steps` and the reasons in `error_message`. No placeholder vectors are created. Run statuses: `processing`, `succeeded` (every step done), `partial` (PostgreSQL ok, a secondary step failed), `failed`.

Inspect runs with `GET /api/v1/ingestion-runs/{ingestion_run_ref_code}` or list them with `GET /api/v1/ingestion-runs?status=partial,failed`. Repair a run from its stored raw file (idempotent upserts, safe to repeat) with `POST /api/v1/ingestion-runs/{ingestion_run_ref_code}/reconcile`, or sweep all of them with `python -m ingestion.reconcile [--status partial,failed] [--limit N]`.

## Hybrid (dense + sparse) search

Search is dense-only by default. Hybrid search adds BGE-M3 sparse vectors fused with RRF; it needs the optional `sparse` extra (`flagembedding`, which pulls in torch and a ~2 GB model), so the default images stay small. To enable it:

1. Set `HYBRID_SEARCH_ENABLED=true`.
2. Langflow container: set `SPARSE_PIP_PACKAGES=FlagEmbedding` (installed on container start).
3. API image (for the enrichment CLI): build with `INSTALL_SPARSE=true`, then run `docker compose run --rm api python -m ingestion.sparse_enrich`. Ingestion itself writes dense vectors only, so re-run the CLI after ingesting new files.
4. Optional: `EMBEDDING_DEVICE=cuda` (fp16 is used only on CUDA), `EMBEDDING_MAX_LENGTH`, `SPARSE_EMBEDDING_MODEL`.

If hybrid search is requested but the extra is missing or the model cannot be loaded, the search logs one warning and falls back to dense-only instead of failing.

## Langflow Mode

Custom components are mounted from `langflow/custom_components` into the Langflow container.

- **Chat** always runs the Langflow flow given by `LANGFLOW_CHAT_FLOW_ID`. Without it, `POST /api/v1/chat/query` returns a configuration error.
- **Ingestion** runs in-process by default. It is routed to Langflow only when both `LANGFLOW_USE_FLOW_FOR_INGEST=true` and `LANGFLOW_INGEST_FLOW_ID` are set; if the flag is true but the id is empty, ingestion silently stays in-process.
- `GET /api/v1/flows`, `GET /api/v1/flows/{id}`, `POST /api/v1/flows/{id}/run` and `POST /api/v1/flows/{id}/advanced-run` proxy to the Langflow REST API, including `output_component` and `session_id`, which the Langflow SDK does not expose.

```env
LANGFLOW_CHAT_FLOW_ID=<flow_id>
LANGFLOW_USE_FLOW_FOR_INGEST=false
LANGFLOW_INGEST_FLOW_ID=<flow_id>
```

## Query API

```bash
curl -X POST http://localhost:8000/api/v1/chat/query \
  -H "Content-Type: application/json" -H "X-API-Key: $API_KEY" \
  -d '{"patient_ref_code":"DR180001474","query":"Tóm tắt tình trạng bệnh gan"}'
```

Request: `query` (1-4000 characters, required), `patient_ref_code` and `session_id` (optional, letters, digits and `_ . : -` only). Response: `{"answer", "session_id", "flow_id"}`.

`patient_ref_code` becomes the patient scope used by every retriever. Without it, patient-specific retrieval (SQL, graph, memory) returns nothing and only general knowledge is available.
