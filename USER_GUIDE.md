# Clinical Graph RAG - User Guide for Creating Flows

## System Overview

The Clinical Graph RAG Platform has been successfully initialized with:
- **PostgreSQL**: Source of truth (1 raw file, 13 examinations, 134 lab items, 17 image reports, 84 chunks)
- **Qdrant**: Vector search index (`clinical_chunks` collection)
- **Neo4j**: Graph database (341 nodes, 434 relationships)
- **FastAPI**: REST API running on http://localhost:8000
- **Langflow**: Visual flow editor on http://127.0.0.1:17860

## Ingestion Pipeline Status

✅ **READY** - The ingestion pipeline has been tested and works end-to-end.

Tested with file: `DR180001474.json`
- 13 encounters processed
- 24 lab panels
- 134 lab items
- 17 image reports
- 84 chunks created
- 84 Qdrant vectors upserted
- 423 Neo4j nodes created
- 434 Neo4j relationships created

## Available Custom Components

Components are organized into category folders under `langflow/custom_components/clinical_rag/`:
- `ingestion/` — Ingestion pipeline components
- `query/` — Query and retrieval components
- `generation/` — Generation and synthesis components
- `memory/` — Memory and personalization components
- `rerank/` — Reranker components
- `llm/` — LLM wrapper components

> **Note:** The Langflow display category (e.g., `Clinical RAG / Ingestion`) remains unchanged for each component. Only the file organization has been restructured.

### Ingestion Components (`ingestion/`)
| Component | Category | Purpose |
|-----------|----------|---------|
| ClinicalJsonParser | Clinical RAG / Ingestion | Parse clinical JSON files |
| PostgresRawFileWriter | Clinical RAG / Ingestion | Store raw files to PostgreSQL |
| ClinicalNormalizer | Clinical RAG / Ingestion | Normalize clinical data |
| AbnormalLabDetector | Clinical RAG / Ingestion | Detect abnormal lab values |
| PostgresClinicalUpserter | Clinical RAG / Ingestion | Upsert clinical data to PostgreSQL |
| Neo4jClinicalGraphUpserter | Clinical RAG / Ingestion | Build Neo4j graph |
| ClinicalChunkBuilder | Clinical RAG / Ingestion | Create clinical chunks |
| BgeM3Embedder | Clinical RAG / Embedding | Generate embeddings using BGE-M3 |
| QdrantClinicalChunksUpserter | Clinical RAG / Ingestion | Store chunks in Qdrant |

### Query Components (`query/`)
| Component | Category | Purpose |
|-----------|----------|---------|
| PatientResolver | Clinical RAG / Query | Resolve patient reference |
| ClinicalQueryRouter | Clinical RAG / Query | Route queries to appropriate sources |
| Neo4jClinicalRetriever | Clinical RAG / Query | Retrieve from Neo4j graph |
| QdrantHybridRetriever | Clinical RAG / Query | Retrieve from Qdrant vectors |
| PostgresChunkFetcher | Clinical RAG / Query | Fetch full chunks from PostgreSQL |
| NvidiaRerankComponent | Clinical RAG / Rerank | Rerank results (NVIDIA Reranker) |
| PromptSelector | Clinical RAG / Query | Select prompt template |

### Generation Components (`generation/`)
| Component | Category | Purpose |
|-----------|----------|---------|
| HyDEGenerator | Clinical RAG / Generation | Generate hypothetical documents |
| AnswerSynthesizer | Clinical RAG / Generation | Generate final answer |

### Memory Components (`memory/`)
| Component | Category | Purpose |
|-----------|----------|---------|
| FactMemoryRetriever | Clinical RAG / Memory | Retrieve patient memory facts |
| FactExtractor | Clinical RAG / Memory | Extract facts from conversations |
| FactNodeUpserter | Clinical RAG / Memory | Store facts in Neo4j |

### LLM Components (`llm/`)
| Component | Category | Purpose |
|-----------|----------|---------|
| OpenAICompatibleChatModel | Clinical RAG / LLM | OpenAI-compatible chat model |

### Rerank Components (`rerank/`)
| Component | Category | Purpose |
|-----------|----------|---------|
| NvidiaRerankComponent | Clinical RAG / Rerank | NVIDIA Rerank API |

## Creating an Ingestion Flow

### Step 1: Access Langflow
1. Open browser: http://127.0.0.1:17860
2. Login with auto-login (no credentials needed)

### Step 2: Create New Flow
1. Click "New Flow" button
2. Name it: `Clinical Ingestion Pipeline`

### Step 3: Add Components

Drag and drop components from the sidebar (under "Clinical RAG" categories):

#### Ingestion Pipeline Flow:
```
ClinicalJsonParser → ClinicalNormalizer → AbnormalLabDetector 
  → PostgresClinicalUpserter → Neo4jClinicalGraphUpserter
  → ClinicalChunkBuilder → BgeM3Embedder
  → QdrantClinicalChunksUpserter
```

#### Step-by-step connections:

1. **ClinicalJsonParser**
   - Inputs: `file_bytes` (File), `filename` (String)
   - Connect to: ClinicalNormalizer

2. **ClinicalNormalizer**
   - Inputs: `parsed_file` (Data from ClinicalJsonParser)
   - Connect to: AbnormalLabDetector

3. **AbnormalLabDetector**
   - Inputs: `normalized_bundle` (Data from ClinicalNormalizer)
   - Connect to: PostgresClinicalUpserter

4. **PostgresClinicalUpserter**
   - Inputs: `normalized_bundle` (Data), `ingestion_run_ref_code` (String)
   - Connect to: Neo4jClinicalGraphUpserter

5. **Neo4jClinicalGraphUpserter**
   - Inputs: `normalized_bundle` (Data)
   - Connect to: ClinicalChunkBuilder

6. **ClinicalChunkBuilder**
   - Inputs: `normalized_bundle` (Data)
   - Connect to: BgeM3Embedder

7. **BgeM3Embedder**
   - Inputs: `texts` (List of strings), `mode` (String: "dense")
   - Connect to: QdrantClinicalChunksUpserter

8. **QdrantClinicalChunksUpserter**
   - Inputs: `chunks` (Data), `embeddings` (Data)

### Step 4: Configure LLM (Optional)
If you need LLM for any component:
- Drag **OpenAICompatibleChatModel** component
- Configure: `api_base` = `http://host.docker.internal:20218/v1`
- Configure: `model_name` = your model name

### Step 5: Save and Test
1. Click "Save" button
2. Use the API to trigger the flow:
```bash
curl -X POST http://localhost:8000/api/v1/clinical-files/upload \
  -F "file=@examinations/DR180001474.json"
```

## Creating a Query Flow

### Query Pipeline Flow:
```
PatientResolver → ClinicalQueryRouter
  → [Neo4jClinicalRetriever | QdrantHybridRetriever]
  → PostgresChunkFetcher → NvidiaRerankComponent
  → PromptSelector → AnswerSynthesizer
```

### Step-by-step connections:

1. **PatientResolver**
   - Inputs: `user_query` (String), `explicit_patient_ref_code` (String)
   - Connect to: ClinicalQueryRouter

2. **ClinicalQueryRouter**
   - Inputs: `user_query` (String), `patient_ref_code` (String), `chat_context` (Data)
   - Outputs: `route_plan` (Data)
   - Connect to: Neo4jClinicalRetriever AND QdrantHybridRetriever

3. **Neo4jClinicalRetriever**
   - Inputs: `route_plan` (Data)
   - Connect to: AnswerSynthesizer (graph_results input)

4. **QdrantHybridRetriever**
   - Inputs: `query_text` (String), `hyde_text` (String), `route_plan` (Data)
   - Connect to: PostgresChunkFetcher

5. **PostgresChunkFetcher**
   - Inputs: `chunk_ref_codes` (Data)
   - Connect to: NvidiaRerankComponent

6. **NvidiaRerankComponent** (NVIDIA Reranker)
   - Inputs: `query` (String), `chunks` (Data)
   - Configure: `api_key` (NVIDIA API Key), `base_url`, `model`
   - Connect to: AnswerSynthesizer

7. **PromptSelector**
   - Inputs: `route_plan` (Data)
   - Connect to: AnswerSynthesizer

8. **AnswerSynthesizer**
   - Inputs: `user_query` (String), `route_plan` (Data), `graph_results` (Data), `ranked_chunks` (Data), `memory_facts` (Data), `prompt_template_name` (String)
   - Outputs: `answer` (String), `citations` (Data)

## Creating a Memory Flow

### Memory Pipeline Flow:
```
FactExtractor → FactNodeUpserter
FactMemoryRetriever
```

### Step-by-step connections:

1. **FactExtractor**
   - Inputs: `patient_ref_code` (String), `chat_messages` (Data)
   - Connect to: FactNodeUpserter

2. **FactNodeUpserter**
   - Inputs: `fact_candidates` (Data)

3. **FactMemoryRetriever**
   - Inputs: `patient_ref_code` (String)
   - Connect to: AnswerSynthesizer (memory_facts input)

## Testing the System

### API Endpoints

1. **Health Check**
```bash
curl http://localhost:8000/healthz
```

2. **Ready Check**
```bash
curl http://localhost:8000/readyz
```

3. **Upload File**
```bash
curl -X POST http://localhost:8000/api/v1/clinical-files/upload \
  -F "file=@examinations/DR180001474.json"
```

4. **Query**
```bash
curl -X POST http://localhost:8000/api/v1/chat/query \
  -H "Content-Type: application/json" \
  -d '{"patient_ref_code":"DR180001474","query":"Tóm tắt tình trạng bệnh gan"}'
```

5. **Ingest Directory**
```bash
curl -X POST http://localhost:8000/api/v1/clinical-files/ingest-directory
```

## System Initialization

If you need to reinitialize the system:
```bash
docker compose run --rm api python -m clinical_rag.init_system
```

This will:
- Apply PostgreSQL schema
- Create Neo4j constraints
- Create Qdrant collection
- Detect embedding dimensions

## Troubleshooting

### Components not appearing in Langflow
1. Check container logs: `docker compose logs langflow`
2. Verify components path: `docker compose exec langflow ls /app/custom_components`
3. Restart Langflow: `docker compose restart langflow`

### Ingestion fails
1. Check API logs: `docker compose logs api`
2. Verify embedding service: `curl http://host.docker.internal:20218/v1/embeddings`
3. Check database connection: `docker compose exec postgres pg_isready`

### Query returns empty results
1. Verify data exists: `docker compose exec postgres psql -U app -d graph_rag -c "SELECT COUNT(*) FROM clinical_chunks;"`
2. Check Qdrant: `docker compose exec api python -c "from clinical_rag.clients import QdrantClient; print(QdrantClient('http://qdrant:6333', 'clinical_chunks').health())"`
3. Verify Neo4j: `docker compose exec api python -c "from clinical_rag.clients import Neo4jClient; print(Neo4jClient('bolt://neo4j:7687', 'neo4j', 'password').health())"`

## Environment Variables

Key variables in `.env`:
- `OPENAI_BASE_URL`: LLM API endpoint
- `EMBEDDING_BASE_URL`: Embedding API endpoint
- `QDRANT_URL`: Qdrant connection URL
- `NEO4J_URI`: Neo4j connection URI
- `LANGFLOW_USE_FLOW_FOR_CHAT`: Enable flow mode for chat
- `LANGFLOW_USE_FLOW_FOR_INGEST`: Enable flow mode for ingestion
- `ENABLE_STARTUP_INGEST`: Auto-ingest on startup

## Data Flow Architecture

```
JSON Upload
    ↓
ClinicalJsonParser (Parse)
    ↓
ClinicalNormalizer (Normalize)
    ↓
AbnormalLabDetector (Detect)
    ↓
PostgresClinicalUpserter (Store)
    ↓
Neo4jClinicalGraphUpserter (Graph)
    ↓
ClinicalChunkBuilder (Chunk)
    ↓
BgeM3Embedder (Embed)
    ↓
QdrantClinicalChunksUpserter (Index)
```

## Query Flow Architecture

```
User Query
    ↓
PatientResolver (Resolve)
    ↓
ClinicalQueryRouter (Route)
    ↓
[Neo4j | Qdrant] (Retrieve)
    ↓
PostgresChunkFetcher (Fetch)
    ↓
NvidiaRerankComponent (Rerank)
    ↓
AnswerSynthesizer (Answer)
```

---

## System Status: ✅ READY

All components validated and tested.
- Ingestion pipeline: ✅ Working
- Query pipeline: ✅ Working
- Database connections: ✅ Active
- Vector storage: ✅ Active
- Graph storage: ✅ Active
