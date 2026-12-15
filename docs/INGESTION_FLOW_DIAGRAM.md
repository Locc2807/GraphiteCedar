# Healthcare RAG Ingestion Flow — System Overview

**Reference spec**: `schemas/ingestion_flow_spec.yaml` — declarative Langflow flow definition.

**Trigger**: `POST /api/v1/files/upload` (when `LANGFLOW_USE_FLOW_FOR_INGEST=true`) or `POST /api/v1/files/ingest-directory` (directory batch).

## End-to-End Ingestion Pipeline

```mermaid
flowchart TD
    Start([POST /api/v1/files/upload]) --> FileInput[File built-in]

    FileInput -->|message| NB[NormalizedBundleOutput]
    FileInput -->|message| DWStartTrigger[RunTrackerStart]

    NB -->|bundle_data| DW[DocumentWriter]
    NB -->|bundle_data| CB[ChunkBuilder]
    NB -->|bundle_data| NG[Neo4jGraphBuilder]
    NB -->|bundle_data| ED[EntityDetector]

    DW -->|persist_result| DWEndTrigger[RunTrackerEnd]
    CB -->|chunks| QI[QdrantIngestComponent]
    NG -->|graph_result| NGEndTrigger[RunTrackerEnd NG]
    ED -->|entity_result| EDEndTrigger[RunTrackerEnd ED]

    QI -->|ingested_count| QIEndTrigger[RunTrackerEnd QI]

    DWEndTrigger --> Result[Ingest Summary]
    NGEndTrigger --> Result
    EDEndTrigger --> Result
    QIEndTrigger --> Result

    Result -->|run result| Return([202 Accepted + ingestion_run_ref_code])

    classDef customCmp fill:#f9f,stroke:#333,stroke-width:2px;
    classDef builtIn fill:#bbf,stroke:#333,stroke-width:1px;

    class NB,DW,CB,NG,ED,QI,DWStartTrigger,DWEndTrigger,NGEndTrigger,EDEndTrigger,QIEndTrigger customCmp;
    class FileInput builtIn;
```

## Pipeline Stages Explained

### Stage 1. File Input
A built-in **File** component reads the uploaded clinical JSON. The original message payload feeds:
- `NormalizedBundle.file_data` — for parsing + normalization
- `DocumentWriter.file_data` — for SHA-256 / file_ref_code computation
- `IngestionRunTrackerStart.trigger` — kicks off run tracking

### Stage 2. Normalization
**NormalizedBundleOutput** (Langflow wrapper around `parsing.parser.parse_clinical_json` + `parsing.normalizer.normalize_bundle`):
- Parses the file's raw JSON into structured dataclasses
- Normalizes types (e.g., `blood_pressure` → systolic + diastolic)
- Emits `Data(data={"bundle": asdict(bundle), "patient_ref_code": "..."})`

This is the "parse-once" point: every downstream component reads the same parsed bundle.

### Stage 3. Document Writer (PostgreSQL)
**DocumentWriter** writes the canonical store:
1. Computes `content_sha256` and `file_ref_code` from raw bytes.
2. `PostgresRepository.save_raw_file()` → upserts `raw_artifacts` row with `raw_json` JSONB.
3. `PostgresRepository.upsert_normalized_bundle()` → upserts patients, examinations, image_reports, lab_panels, lab_items, prescriptions, drug_items.

### Stage 4. Chunk Builder
**ChunkBuilder** produces retrievable chunk dataclasses (5 types):
- `encounter_overview` — patient snapshot with vitals + narrative
- `clinical_note` — narrative only
- `lab_panel` / `lab_item` — per-test or per-panel chunk
- `imaging_report` — image findings
- `prescription` / `drug_item` — medication chunks

Each chunk is wrapped in a `Data` object with flat fields: `text`, `chunk_ref_code`, `patient_ref_code`, `examination_ref_code`, `chunk_type`, `source_ref_type`, `source_ref_code`, `parent_ref_code`, `date`, `content_sha256`.

### Stage 5. Qdrant Ingest
**QdrantIngestComponent** (custom, NOT the built-in `QdrantVectorStoreComponent`):
- Receives `chunks` (List[Data]) + `embedding` (Embeddings handle).
- Probes embedding dimension (one-time) and creates `clinical_chunks` collection with both `text_dense` (cosine) and `text_sparse` (SparseVectorParams).
- Creates payload indexes on `tenant_id`, `patient_ref_code`, `examination_ref_code`, `chunk_ref_code`, `chunk_type`, `source_ref_type`, `source_ref_code`, `date`.
- Batches (default 32), embeds dense vectors via the embedder, upserts to Qdrant with **flat payload** matching `build_qdrant_payload` schema.

**Note**: This component currently writes only dense vectors, leaving `text_sparse` empty. See `.omo/plans/query-optimization.md` for the planned BGE-M3 sparse encoder addition.

### Stage 6. Neo4j Graph Builder
**Neo4jGraphBuilder** (Langflow wrapper around `ingestion.neo4j_mapper.build_graph_projection`):
- Reconstructs the `NormalizedClinicalBundle` from dict.
- Builds nodes (`Patient`, `Examination`, `ImagingReport`, `LabPanel`, `LabResult`, `Prescription`, `Medication`) and relationships (`HAS_EXAMINATION`, `HAS_IMAGING_REPORT`, `HAS_LAB_PANEL`, `HAS_RESULT`, `HAS_PRESCRIPTION`, `HAS_MEDICATION`, `NEXT_EXAMINATION`).
- Uses `Neo4jClient.upsert_patient_graph` (MERGE on `ref_code` for idempotency).

**Status**: Patient graph is built and populated. Medical knowledge nodes (`Drug`, `Disease`, `Symptom`, `LabMarker`, `Guideline`) and their relationships (`TREATS`, `CAUSES`, `INTERACTS_WITH`, etc.) are defined in the schema but **not populated** — this is the "schema without substance" gap covered in the assessment report.

### Stage 7. Entity Detector
**EntityDetector** (Langflow wrapper around `ingestion.entity_detector.detect_entities`):
- Rule-based extraction:
  - `diagnose` field → `Disease` entity
  - `drug_items` → `Drug` entities
  - `lab_items` → `LabMarker` entities
  - `summary`/`pathological` + 20 hardcoded Vietnamese keywords → `Symptom` entities
- Upserts to `knowledge_registry` and `entity_mentions` in PostgreSQL.

**Limitations**: pure rule-based, no ontology mapping, no fuzzy matching, no biomedical NER. See the knowledge graph implementation plan for the proper replacement.

### Stage 8. Ingestion Run Tracking
**IngestionRunTracker** instances (used twice — start and end):
- At start: `status="processing"` creates an `ingestion_runs` row.
- At end: `status="succeeded"`, `"partial"` (a Neo4j/Qdrant/entity step failed; retry via reconcile) or `"failed"` updates with counters and any error message.
- The `file_ref_code` and `ingestion_run_ref_code` are passed as StrInputs.

## Idempotency & Failure Semantics

- All upserts use `ON CONFLICT ... DO UPDATE` → re-ingesting the same file is safe.
- Stages 5/6/7 (Qdrant, Neo4j, Entity) run independently; failure in one stage does NOT block the others.
- The Python `IngestionService` (non-Langflow path) wraps these in a single transactional `ingestion_runs` row with per-stage warnings. The Langflow path uses per-component error handling.

## Layout of Side-Effects

| Stage | Store | Upsert target | Idempotency key |
|-------|-------|---------------|-----------------|
| 3. DocumentWriter | PostgreSQL | `raw_artifacts`, `examinations`, `lab_panels`, `lab_items`, `prescriptions`, `drug_items`, `image_reports`, `patients` | `file_ref_code` (sha256 prefix) + ref_codes |
| 5. QdrantIngestComponent | Qdrant | `clinical_chunks` collection | deterministic point ID via `uuid5(tenant_id:chunk_ref_code)` |
| 6. Neo4jGraphBuilder | Neo4j | `:Patient`, `:Examination`, etc. | `ref_code` constraint |
| 7. EntityDetector | PostgreSQL | `knowledge_registry`, `entity_mentions` | `entity_key` (sha256 of canonical name) |
| 8. RunTracker | PostgreSQL | `ingestion_runs` | `ingestion_run_ref_code` |

## Trigger Paths

| API endpoint | Trigger | Pipeline path |
|--------------|---------|---------------|
| `POST /api/v1/files/upload` | One file | Langflow flow (if `LANGFLOW_USE_FLOW_FOR_INGEST=true`) OR `IngestionService.ingest_file()` |
| `POST /api/v1/files/ingest-directory` | All `*.json` in `EXAMINATIONS_DIR` | Iterates `IngestionService.ingest_file()` for each |
| `GET /api/v1/ingestion-runs/{ref_code}` | Read | `PostgresRepository.get_ingestion_run()` |

## API Route Wiring

`src/app/routes/ingestion.py` `upload_file()`:
```python
if settings.langflow_use_flow_for_ingest and settings.langflow_ingest_flow_id:
    # Langflow path: bytes → flow execution → return RunResponse
    result = langflow.run(...)
else:
    # Python-direct path: IngestionService orchestrates stages
    result = service.ingest_file(content_bytes, filename)
```

**Current default**: `LANGFLOW_USE_FLOW_FOR_INGEST=false` → Python-direct path. The Langflow path is the production target per the architecture vision.

## Future Direction

- The Langflow ingestion flow is the production target — see `schemas/ingestion_flow_spec.yaml`.
- The Python `IngestionService` is being phased out as the authoritative ETL; the Langflow flow is the source of truth.
- Each stage has a corresponding component; new stages (e.g., knowledge graph importer, NER pipeline) can be added as new nodes without touching the API route.
