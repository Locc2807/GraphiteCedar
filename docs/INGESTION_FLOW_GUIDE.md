# Clinical Graph RAG - Ingestion Flow Guide

## ⚠️ IMPORTANT: Ingestion Pipeline is Priority

This document provides step-by-step instructions to create the ingestion flow in Langflow.

## System Status

✅ **All systems operational**
- **Tests**: 152 passed, 4 skipped
- **API**: http://localhost:8000 (health: ok, ready: ok)
- **PostgreSQL**: Connected (1 raw file, 13 examinations, 134 lab items, 84 chunks)
- **Qdrant**: Connected (clinical_chunks collection exists)
- **Neo4j**: Connected (341 nodes, 434 relationships)
- **Langflow**: http://127.0.0.1:17860

## Prerequisites

1. Docker containers are running:
```bash
docker compose up -d
```

2. System is initialized:
```bash
docker compose run --rm api python -m clinical_rag.init_system
```

3. Verify health:
```bash
curl http://localhost:8000/healthz
curl http://localhost:8000/readyz
```

## Step 1: Access Langflow

1. Open browser: http://127.0.0.1:17860
2. You should see the Langflow dashboard
3. If prompted to login, use auto-login (no credentials needed)

## Step 2: Create New Ingestion Flow

1. Click **"New Flow"** button (top right)
2. Name the flow: `Clinical Ingestion Pipeline`
3. Click **"Create"**

## Step 3: Add Components

### 3.1 ClinicalJsonParser
1. In the sidebar, look for **"Clinical RAG / Ingestion"** category
2. Find **ClinicalJsonParser** component
3. Drag it to the canvas
4. Configure inputs:
   - `file_bytes`: Connect to a File component (or leave as input)
   - `filename`: Connect to a Text Input component

### 3.2 ClinicalNormalizer
1. Drag **ClinicalNormalizer** from sidebar
2. Connect output from ClinicalJsonParser to input of ClinicalNormalizer

### 3.3 AbnormalLabDetector
1. Drag **AbnormalLabDetector** from sidebar
2. Connect output from ClinicalNormalizer to input

### 3.4 PostgresClinicalUpserter
1. Drag **PostgresClinicalUpserter** from sidebar
2. Connect output from AbnormalLabDetector to input
3. Configure:
   - `ingestion_run_ref_code`: Generate a unique ID (e.g., `INGEST:001`)

### 3.5 Neo4jClinicalGraphUpserter
1. Drag **Neo4jClinicalGraphUpserter** from sidebar
2. Connect output from PostgresClinicalUpserter to input

### 3.6 ClinicalChunkBuilder
1. Drag **ClinicalChunkBuilder** from sidebar
2. Connect output from Neo4jClinicalGraphUpserter to input

### 3.7 BgeM3Embedder
1. Drag **BgeM3Embedder** from sidebar
2. Connect output from ClinicalChunkBuilder to input

### 3.8 QdrantClinicalChunksUpserter
1. Drag **QdrantClinicalChunksUpserter** from sidebar
2. Connect output from BgeM3Embedder to input

## Step 4: Connect the Flow

The complete flow should look like:

```
[File Input] ──> [ClinicalJsonParser] ──> [ClinicalNormalizer] 
                                                    │
                                                    ▼
[AbnormalLabDetector] ──> [PostgresClinicalUpserter] ──> [Neo4jClinicalGraphUpserter]
                                                          │
                                                          ▼
[ClinicalChunkBuilder] ──> [BgeM3Embedder] ──> [QdrantClinicalChunksUpserter]
```

### Connection Details:

1. **ClinicalJsonParser** → **ClinicalNormalizer**
   - Output: `parsed_file` → Input: `parsed_file`

2. **ClinicalNormalizer** → **AbnormalLabDetector**
   - Output: `normalized_bundle` → Input: `normalized_bundle`

3. **AbnormalLabDetector** → **PostgresClinicalUpserter**
   - Output: `normalized_bundle` → Input: `normalized_bundle`

4. **PostgresClinicalUpserter** → **Neo4jClinicalGraphUpserter**
   - Output: `postgres_upsert_report` → Input: `normalized_bundle`

5. **Neo4jClinicalGraphUpserter** → **ClinicalChunkBuilder**
   - Output: `neo4j_upsert_report` → Input: `normalized_bundle`

6. **ClinicalChunkBuilder** → **BgeM3Embedder**
   - Output: `chunks` → Input: `texts`

7. **BgeM3Embedder** → **QdrantClinicalChunksUpserter**
   - Output: `embeddings` → Input: `embeddings`

## Step 5: Add Input Components

### File Input
1. Drag **File** component from **"Inputs"** category
2. Connect to ClinicalJsonParser's `file_bytes` input
3. Configure:
   - Allowed file types: `.json`

### Text Input (for filename)
1. Drag **Text Input** component from **"Inputs"** category
2. Connect to ClinicalJsonParser's `filename` input
3. Set default value: `clinical_data.json`

## Step 6: Add Output Components

### Success Output
1. Drag **Text Output** component from **"Outputs"** category
2. Connect from QdrantClinicalChunksUpserter's output
3. Label: "Ingestion Complete"

## Step 7: Save and Test

1. Click **"Save"** button (top right)
2. Name the flow: `Clinical Ingestion Pipeline`
3. Click **"Save Flow"**

## Step 8: Test the Flow

### Method 1: Via Langflow UI
1. Click **"Playground"** tab
2. Upload a JSON file (e.g., `DR180001474.json`)
3. Click **"Run"** button
4. Check the output for success message

### Method 2: Via API
```bash
# Upload and ingest a file
curl -X POST http://localhost:8000/api/v1/clinical-files/upload \
  -F "file=@examinations/DR180001474.json"

# Response should show:
# {
#   "file_ref_code": "FILE:...",
#   "ingestion_run_ref_code": "INGEST:...",
#   "status": "succeeded",
#   "counters": {
#     "encounters": 13,
#     "lab_panels": 24,
#     "lab_items": 134,
#     "image_reports": 17,
#     "chunks": 84,
#     "qdrant_upserts": 84,
#     "neo4j_nodes": 423,
#     "neo4j_relationships": 434
#   }
# }
```

### Method 3: Ingest entire directory
```bash
# Ingest all files in examinations directory
curl -X POST http://localhost:8000/api/v1/clinical-files/ingest-directory
```

## Step 9: Verify Data

### Check PostgreSQL
```bash
docker compose exec -T postgres psql -U app -d graph_rag -c "
SELECT 'raw_files' as table, COUNT(*) as count FROM raw_clinical_files
UNION ALL SELECT 'examinations', COUNT(*) FROM examinations
UNION ALL SELECT 'lab_items', COUNT(*) FROM lab_items
UNION ALL SELECT 'clinical_chunks', COUNT(*) FROM clinical_chunks;
"
```

### Check Qdrant
```bash
docker compose exec api python -c "
from clinical_rag.clients import QdrantClient
from clinical_rag.config import get_settings
s = get_settings()
q = QdrantClient(s.qdrant_url, s.qdrant_collection)
print('Collection exists:', q.health())
"
```

### Check Neo4j
```bash
docker compose exec api python -c "
from clinical_rag.clients import Neo4jClient
from clinical_rag.config import get_settings
s = get_settings()
n = Neo4jClient(s.neo4j_uri, s.neo4j_user, s.neo4j_password)
with n._driver().session() as session:
    nodes = session.run('MATCH (n) RETURN count(n) as c').single()['c']
    rels = session.run('MATCH ()-[r]->() RETURN count(r) as c').single()['c']
    print(f'Neo4j: {nodes} nodes, {rels} relationships')
"
```

## Troubleshooting

### Issue: Components not showing in sidebar
**Solution:**
```bash
# Restart Langflow container
docker compose restart langflow

# Check logs
docker compose logs langflow

# Verify components are mounted
docker compose exec langflow ls /app/custom_components/clinical_rag/
```

### Issue: Ingestion fails
**Solution:**
```bash
# Check API logs
docker compose logs api

# Verify embedding service is accessible
curl http://host.docker.internal:20218/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"model":"test","input":["hello"]}'

# Check database connections
docker compose exec postgres pg_isready -U app
docker compose exec neo4j cypher-shell -u neo4j -p password "RETURN 1"
```

### Issue: Qdrant collection not found
**Solution:**
```bash
# Reinitialize system
docker compose run --rm api python -m clinical_rag.init_system
```

### Issue: Neo4j constraints missing
**Solution:**
```bash
# Apply constraints manually
docker compose exec -T neo4j cypher-shell -u neo4j -p password < schemas/neo4j_constraints.cypher
```

## Component Reference

### Ingestion Components

| Component | Input | Output | Description |
|-----------|-------|--------|-------------|
| ClinicalJsonParser | file_bytes, filename | parsed_file | Parse clinical JSON |
| ClinicalNormalizer | parsed_file | normalized_bundle | Normalize data |
| AbnormalLabDetector | normalized_bundle | normalized_bundle | Detect abnormal labs |
| PostgresClinicalUpserter | normalized_bundle, ingestion_run_ref_code | postgres_upsert_report | Store in PostgreSQL |
| Neo4jClinicalGraphUpserter | normalized_bundle | neo4j_upsert_report | Build graph |
| ClinicalChunkBuilder | normalized_bundle | chunks | Create chunks |
| BgeM3Embedder | texts, mode | embeddings | Generate embeddings |
| QdrantClinicalChunksUpserter | chunks, embeddings | qdrant_upsert_report | Store in Qdrant |

### Query Components

| Component | Input | Output | Description |
|-----------|-------|--------|-------------|
| PatientResolver | user_query, explicit_patient_ref_code | patient_ref_code | Resolve patient |
| ClinicalQueryRouter | user_query, patient_ref_code, chat_context | route_plan | Route query |
| Neo4jClinicalRetriever | route_plan | graph_results | Neo4j retrieval |
| QdrantHybridRetriever | query_text, hyde_text, route_plan | candidates | Qdrant retrieval |
| PostgresChunkFetcher | chunk_ref_codes | chunks | Fetch chunks |
| NvidiaRerankComponent | query, chunks | ranked_chunks | Rerank results |
| PromptSelector | route_plan | prompt_template_name, prompt_inputs | Select prompt |
| AnswerSynthesizer | user_query, route_plan, graph_results, ranked_chunks, memory_facts, prompt_template_name | answer, citations | Generate answer |

### Memory Components

| Component | Input | Output | Description |
|-----------|-------|--------|-------------|
| FactExtractor | patient_ref_code, chat_messages | fact_candidates | Extract facts |
| FactNodeUpserter | fact_candidates | fact_upsert_report | Store facts |
| FactMemoryRetriever | patient_ref_code | memory_facts | Retrieve facts |

## Data Flow Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                    INGESTION PIPELINE                         │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  [JSON File]                                                  │
│     ↓                                                        │
│  ClinicalJsonParser ──→ Parsed File                           │
│     ↓                                                        │
│  ClinicalNormalizer ──→ Normalized Bundle                     │
│     ↓                                                        │
│  AbnormalLabDetector ──→ Normalized Bundle (with flags)       │
│     ↓                                                        │
│  PostgresClinicalUpserter ──→ PostgreSQL                      │
│     ↓                                                        │
│  Neo4jClinicalGraphUpserter ──→ Neo4j Graph                 │
│     ↓                                                        │
│  ClinicalChunkBuilder ──→ Chunks                           │
│     ↓                                                        │
│  BgeM3Embedder ──→ Embeddings                                │
│     ↓                                                        │
│  QdrantClinicalChunksUpserter ──→ Qdrant Index              │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

## Next Steps

After creating the ingestion flow:

1. **Test with real data**: Upload a clinical JSON file
2. **Verify data**: Check all three databases
3. **Create query flow**: Build the query pipeline (see USER_GUIDE.md)
4. **Create memory flow**: Build the memory pipeline (see USER_GUIDE.md)
5. **Test end-to-end**: Query the system with a clinical question

## API Endpoints

### Upload File
```bash
curl -X POST http://localhost:8000/api/v1/clinical-files/upload \
  -F "file=@examinations/DR180001474.json"
```

### Ingest Directory
```bash
curl -X POST http://localhost:8000/api/v1/clinical-files/ingest-directory
```

### Query
```bash
curl -X POST http://localhost:8000/api/v1/chat/query \
  -H "Content-Type: application/json" \
  -d '{"patient_ref_code":"DR180001474","query":"Tóm tắt tình trạng bệnh gan"}'
```

## Support

For issues or questions:
1. Check system health: `curl http://localhost:8000/healthz`
2. Check logs: `docker compose logs [service_name]`
3. Restart services: `docker compose restart`
4. Reinitialize: `docker compose run --rm api python -m clinical_rag.init_system`

---

**System Status**: ✅ READY FOR INGESTION

**Last Updated**: 2026-06-12
