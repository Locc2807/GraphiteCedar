# Clinical Graph RAG — System Architecture

> **Version:** 1.0  
> **Last updated:** 2026-06-12  
> **Patient cohort:** DR180001474 with 13 examinations, 134 lab items, 17 image reports

---

## Table of Contents

1. [System Overview](#1-system-overview)
2. [High-Level Architecture](#2-high-level-architecture)
3. [Data Stores](#3-data-stores)
   - [3.1 PostgreSQL — Source of Truth](#31-postgresql--source-of-truth)
   - [3.2 Neo4j — Clinical Graph Projection](#32-neo4j--clinical-graph-projection)
   - [3.3 Qdrant — Hybrid Retrieval Index](#33-qdrant--hybrid-retrieval-index)
4. [Chunk System](#4-chunk-system)
5. [Graph Model](#5-graph-model)
6. [Source Code Map](#6-source-code-map)
7. [Ingestion Pipeline](#7-ingestion-pipeline)
8. [Query Pipeline](#8-query-pipeline)
9. [Langflow Custom Components](#9-langflow-custom-components)
10. [API Endpoints](#10-api-endpoints)
11. [Prompt Templates](#11-prompt-templates)
12. [Configuration & Environment](#12-configuration--environment)

---

## 1. System Overview

The Clinical Graph RAG system ingests structured JSON medical examination files, normalizes them, and stores them across three data stores with complementary responsibilities:

```
                           ┌──────────────────────────────────────┐
                           │          Clinical JSON File          │
                           │       (Array of examinations)        │
                           └──────────────┬───────────────────────┘
                                          │
                                          ▼
                           ┌──────────────────────────────────────┐
                           │         Ingestion Pipeline           │
                           │   Parse → Normalize → Chunk → Store │
                           └──────┬──────────┬──────────┬────────┘
                                  │          │          │
                    ┌─────────────┘          │          └──────────────┐
                    ▼                        ▼                        ▼
       ┌──────────────────────┐ ┌──────────────────────┐ ┌──────────────────────┐
       │     PostgreSQL       │ │        Neo4j         │ │       Qdrant         │
       │   Source of Truth    │ │   Graph Projection   │ │  Vector/Hybrid Index │
       │                      │ │                      │ │                      │
       │ • Raw JSON (archive) │ │ • Patient timelines  │ │ • Dense vectors      │
       │ • Normalized records │ │ • Clinical rel'ships │ │ • Sparse vectors     │
       │ • Full chunk text    │ │ • FactNode memory    │ │ • Minimal payload    │
       │ • Ingestion logs     │ │ • Lab/medication map │ │ • chunk_ref_code ref │
       │ • Chat sessions      │ │ • Encounter chain    │ │ • Filterable fields  │
       └──────────────────────┘ └──────────────────────┘ └──────────────────────┘
                                  │          │                         │
                                  └──────────┼─────────────────────────┘
                                             ▼
                           ┌──────────────────────────────────────┐
                           │          Query Pipeline              │
                           │  Route → Retrieve → Rerank → Answer  │
                           └──────────────────────────────────────┘
                                             │
                                             ▼
                           ┌──────────────────────────────────────┐
                           │     FastAPI / Langflow Gateway       │
                           └──────────────────────────────────────┘
```

**Core design principles:**

| Principle | Description |
|-----------|-------------|
| **PostgreSQL is source of truth** | PostgreSQL can fully rebuild Neo4j and Qdrant from scratch |
| **Qdrant has minimal payload** | Never stores full clinical text — only `chunk_ref_code` + filterable fields |
| **Neo4j is a graph projection** | Relationships, timelines, structured facts only |
| **Chunks are schema-aware** | Chunk types match clinical domain structure (lab panel, imaging, prescription) |
| **Thin Langflow wrappers** | All business logic lives in importable `clinical_rag` Python modules |
| **Idempotent ingestion** | Same file + same content = no duplicate records |

---

## 2. High-Level Architecture

### Container Topology

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│   FastAPI    │     │  PostgreSQL  │     │    Neo4j     │     │   Qdrant     │
│  :8000       │     │  :5432       │     │  :7687       │     │  :6333       │
│  api service │────▶│  graph_rag   │     │  graph_rag   │     │  clinical_   │
│              │     │              │     │              │     │  chunks      │
└──────┬───────┘     └──────────────┘     └──────────────┘     └──────────────┘
       │                                                        ┌──────────────┐
       │                                                        │  Langflow    │
       └────────────────────────────────────────────────────────▶│  :7860       │
                                                                │  custom comp │
                                                                └──────────────┘
                                                                       │
                                                                       ▼
                                                          ┌──────────────────────┐
                                                          │  LLM / Embedding     │
                                                          │  host.docker.internal │
                                                          │  :20218/v1           │
                                                          └──────────────────────┘
```

### Docker Compose Services

| Service | Image | Port | Purpose |
|---------|-------|------|---------|
| `api` | Custom Python | 8000 | FastAPI application server |
| `postgres` | postgres:16 | 5432 | Relational source of truth |
| `neo4j` | neo4j:5 | 7687 (bolt), 7474 (HTTP) | Clinical graph database |
| `qdrant` | qdrant/qdrant | 6333 | Vector/hybrid search engine |
| `langflow` | langflowai/langflow | 7860 | Visual flow orchestration |

### Container Networking

- Containers reach LLM/embedding model services via `host.docker.internal:20218`
- Docker Compose `extra_hosts` ensures `host.docker.internal` resolves
- All services are on the same Docker network

---

## 3. Data Stores

### 3.1 PostgreSQL — Source of Truth

**Database:** `graph_rag`  
**Schema:** Explicit, no ORM — raw SQL DDL at `schemas/postgres_schema.sql`  
**Role:** Can fully rebuild Neo4j and Qdrant from this data alone

#### Table: `raw_clinical_files`

Stores the original uploaded JSON payload as a durable archive.

| Column | Type | Description |
|--------|------|-------------|
| `file_ref_code` | TEXT PK | Stable hash-derived reference (`FILE:<sha256[:16]>`) |
| `filename` | TEXT | Temporary/internal filename |
| `original_filename` | TEXT NOT NULL | Original uploaded filename |
| `tenant_id` | TEXT NOT NULL DEFAULT 'default' | Multi-tenant partition |
| `patient_ref_code` | TEXT | Inferred from examination data (nullable for partial files) |
| `content_sha256` | TEXT NOT NULL | SHA-256 of raw JSON content |
| `raw_json` | JSONB NOT NULL | Complete original JSON payload |
| `uploaded_at` | TIMESTAMPTZ | Upload timestamp |
| `ingestion_status` | TEXT DEFAULT 'uploaded' | Lifecycle: `uploaded`, `processing`, `completed`, `failed` |

#### Table: `ingestion_runs`

Tracks every ingestion attempt with status and counters.

| Column | Type | Description |
|--------|------|-------------|
| `ingestion_run_ref_code` | TEXT PK | `INGEST:<sha256[:16]>` |
| `file_ref_code` | TEXT NOT NULL FK→`raw_clinical_files` | Reference to source file |
| `status` | TEXT NOT NULL | `processing`, `succeeded`, `failed` |
| `created_at` | TIMESTAMPTZ | Creation timestamp |
| `started_at` | TIMESTAMPTZ | Processing start timestamp |
| `finished_at` | TIMESTAMPTZ | Processing end timestamp |
| `error_message` | TEXT | Error details if failed |
| `counters` | JSONB DEFAULT '{}' | Detailed counters: encounters, lab_panels, lab_items, image_reports, prescriptions, drug_items, chunks, qdrant_upserts, neo4j_nodes, neo4j_relationships |

#### Table: `patients`

Tracks patient existence and visit timeline.

| Column | Type | Description |
|--------|------|-------------|
| `patient_ref_code` | TEXT PK | Stable patient identifier from source JSON |
| `tenant_id` | TEXT NOT NULL DEFAULT 'default' | Multi-tenant partition |
| `created_at` | TIMESTAMPTZ | First seen in system |
| `updated_at` | TIMESTAMPTZ | Last record update |
| `first_seen_at` | TIMESTAMPTZ | Date of earliest encounter |
| `last_seen_at` | TIMESTAMPTZ | Date of latest encounter |

#### Table: `examinations`

Core encounter/visit records with normalized vitals.

| Column | Type | Description |
|--------|------|-------------|
| `examination_ref_code` | TEXT PK | Stable encounter identifier |
| `patient_ref_code` | TEXT NOT NULL FK→`patients` | Owning patient |
| `tenant_id` | TEXT DEFAULT 'default' | Tenant partition |
| `file_ref_code` | TEXT FK→`raw_clinical_files` | Source upload file |
| `date_of_examination` | DATE | Encounter date |
| `address` | TEXT | Facility/address of examination |
| `cause_of_examination` | TEXT | Reason for the encounter |
| `pathological_raw` | TEXT | Raw pathological findings text |
| `pathological` | TEXT | Normalized pathological text |
| `medical_history_raw` | TEXT | Raw medical history text |
| `medical_history` | TEXT | Normalized medical history |
| `diagnose_raw` | TEXT | Raw diagnosis text |
| `diagnose` | TEXT | Normalized diagnosis |
| `summary_raw` | TEXT | Raw summary text |
| `summary` | TEXT | Normalized summary |
| `note_raw` | TEXT | Raw clinical note text |
| `note` | TEXT | Normalized clinical note |
| `blood_pressure_raw` | TEXT | Raw blood pressure string (e.g. `130/82`) |
| `systolic` | INTEGER | Parsed systolic value |
| `diastolic` | INTEGER | Parsed diastolic value |
| `heart_rate_raw` | TEXT | Raw heart rate string |
| `heart_rate_num` | NUMERIC | Parsed heart rate number |
| `temperature_raw` | TEXT | Raw temperature string |
| `temperature_num` | NUMERIC | Parsed temperature value |
| `breathing_rate_raw` | TEXT | Raw breathing rate string |
| `breathing_rate_num` | NUMERIC | Parsed breathing rate |
| `weight_raw` | TEXT | Raw weight string |
| `weight_num` | NUMERIC | Parsed weight (kg) |
| `height_raw` | TEXT | Raw height string |
| `height_num` | NUMERIC | Parsed height (cm) |
| `bmi_raw` | TEXT | Raw BMI string |
| `bmi_num` | NUMERIC | Parsed BMI value |
| `examined_by` | TEXT | Doctor/facility code |
| `examined_by_name` | TEXT | Doctor name |
| `site_code` | TEXT | Site/facility identifier |
| `raw_payload` | JSONB NOT NULL | Original examination JSON (self-contained reference) |
| `content_sha256` | TEXT NOT NULL | Content hash for idempotency |
| `created_at` | TIMESTAMPTZ | Record creation timestamp |
| `updated_at` | TIMESTAMPTZ | Last update timestamp |

**Indexes:** `(patient_ref_code, date_of_examination DESC)`

#### Table: `image_reports`

Imaging/procedure reports associated with examinations.

| Column | Type | Description |
|--------|------|-------------|
| `image_analyse_ref_code` | TEXT PK | Stable imaging report identifier |
| `examination_ref_code` | TEXT NOT NULL FK→`examinations` | Parent encounter |
| `patient_ref_code` | TEXT NOT NULL FK→`patients` | Owning patient |
| `date_of_examination` | DATE | Exam date for this imaging |
| `action_code` | TEXT | Procedure/imaging code |
| `action_name` | TEXT | Procedure/imaging name |
| `request` | TEXT | Clinical indication/request text |
| `summary` | TEXT | Radiologist findings summary |
| `image_links` | JSONB DEFAULT '[]' | Links to actual image files |
| `raw_payload` | JSONB NOT NULL | Original imaging JSON (self-contained) |
| `content_sha256` | TEXT NOT NULL | Content hash |

**Indexes:** `(patient_ref_code, date_of_examination DESC)`

#### Table: `lab_panels`

Lab panel/order grouping containing multiple test items.

| Column | Type | Description |
|--------|------|-------------|
| `test_ref_code` | TEXT PK | Stable panel identifier |
| `examination_ref_code` | TEXT NOT NULL FK→`examinations` | Parent encounter |
| `patient_ref_code` | TEXT NOT NULL FK→`patients` | Owning patient |
| `test_code` | TEXT | Order/code for the panel |
| `examination_code` | TEXT | Examination code |
| `action_code` | TEXT | Lab action/service code |
| `action_name` | TEXT | Human-readable panel name |
| `raw_payload` | JSONB NOT NULL | Original panel JSON |
| `content_sha256` | TEXT NOT NULL | Content hash |

**Indexes:** `(patient_ref_code)`

#### Table: `lab_items`

Individual lab test results — the richest clinical measurement table.

| Column | Type | Description |
|--------|------|-------------|
| `test_item_ref_code` | TEXT PK | Stable test item identifier |
| `test_ref_code` | TEXT NOT NULL FK→`lab_panels` | Parent panel |
| `examination_ref_code` | TEXT NOT NULL FK→`examinations` | Parent encounter |
| `patient_ref_code` | TEXT NOT NULL FK→`patients` | Owning patient |
| `date_of_examination` | DATE | Date of measurement |
| `action_code` | TEXT | Test code |
| `action_name` | TEXT | Test name (e.g., "ALT", "HbA1c") |
| `canonical_name` | TEXT | Normalized test name for concept matching |
| `result_raw` | TEXT | Original result string |
| `results_raw` | TEXT | Same as result_raw (dual naming) |
| `value_num` | NUMERIC | Parsed numeric result value |
| `result_num` | NUMERIC | Same as value_num |
| `result_text` | TEXT | Non-numeric result text |
| `unit` | TEXT | Measurement unit (e.g., "U/L", "%") |
| `normal_value_raw` | TEXT | Normal range string (e.g., "3.9 - 6.4") |
| `normal_low` | NUMERIC | Parsed lower bound of normal range |
| `normal_high` | NUMERIC | Parsed upper bound of normal range |
| `normal_operator` | TEXT | Operator for single-bound normal (e.g., ">", "<") |
| `abnormal_flag` | BOOLEAN | `true` if abnormal, `false` if normal, `null` if unknown |
| `abnormal_direction` | TEXT | `high`, `low`, `qualitative`, or `unknown` |
| `abnormal_reason` | TEXT | Human-readable reason for abnormal classification |
| `raw_payload` | JSONB NOT NULL | Original test item JSON |
| `content_sha256` | TEXT NOT NULL | Content hash |

**Indexes:**
- `(patient_ref_code, date_of_examination DESC)`
- `(canonical_name)`
- `(patient_ref_code, abnormal_flag)` WHERE `abnormal_flag IS TRUE`

#### Table: `prescriptions`

Prescription/medication orders (header level).

| Column | Type | Description |
|--------|------|-------------|
| `drug_ref_code` | TEXT PK | Stable prescription identifier |
| `examination_ref_code` | TEXT NOT NULL FK→`examinations` | Parent encounter |
| `patient_ref_code` | TEXT NOT NULL FK→`patients` | Owning patient |
| `notes` | TEXT | Prescription notes/instructions |
| `raw_payload` | JSONB NOT NULL | Original prescription JSON |
| `content_sha256` | TEXT NOT NULL | Content hash |

#### Table: `drug_items`

Individual medication line items within a prescription.

| Column | Type | Description |
|--------|------|-------------|
| `drug_item_ref_code` | TEXT PK | Stable drug item identifier |
| `drug_ref_code` | TEXT NOT NULL FK→`prescriptions` | Parent prescription |
| `examination_ref_code` | TEXT NOT NULL FK→`examinations` | Parent encounter |
| `patient_ref_code` | TEXT NOT NULL FK→`patients` | Owning patient |
| `unit_code` | TEXT | Unit/dosage form code |
| `unit_name` | TEXT | Unit name (e.g., "tablet", "ml") |
| `supplies_code` | TEXT | Medication/supply code |
| `supplies_name` | TEXT | Medication name (e.g., "Paracetamol") |
| `canonical_drug_name` | TEXT | Normalized drug name for concept matching |
| `quantity_raw` | TEXT | Raw quantity/dosage string |
| `quantity_num` | NUMERIC | Parsed quantity number |
| `uses` | TEXT | Usage instructions (e.g., "uống 1 viên/ngày") |
| `raw_payload` | JSONB NOT NULL | Original drug item JSON |
| `content_sha256` | TEXT NOT NULL | Content hash |

**Indexes:**
- `(patient_ref_code)`
- `(canonical_drug_name)`

#### Table: `clinical_chunks`

Full chunk text storage — the bridge between Qdrant and LLM.

| Column | Type | Description |
|--------|------|-------------|
| `chunk_ref_code` | TEXT PK | `CHK:<patient>:<chunk_type>:<source_ref>:<hash[:12]>` |
| `tenant_id` | TEXT NOT NULL DEFAULT 'default' | Multi-tenant partition |
| `patient_ref_code` | TEXT NOT NULL FK→`patients` | Owning patient |
| `examination_ref_code` | TEXT FK→`examinations` | Parent encounter (nullable for cross-encounter chunks) |
| `chunk_type` | TEXT NOT NULL | Enumerated chunk type (see §4 Chunk System) |
| `source_ref_type` | TEXT NOT NULL | Origin entity type: `examination`, `test`, `test_item`, `image_analyse`, `drug`, `drug_item`, `derived_condition`, `fact` |
| `source_ref_code` | TEXT NOT NULL | Reference to the source entity |
| `parent_ref_code` | TEXT | Parent hierarchy reference |
| `date` | DATE | Associated clinical date |
| `is_abnormal` | BOOLEAN NOT NULL DEFAULT false | Whether chunk contains abnormal data |
| `text_for_embedding` | TEXT NOT NULL | Text sent to embedding model (same as text_for_llm by default) |
| `text_for_llm` | TEXT NOT NULL | Full narrative text for LLM consumption |
| `content_sha256` | TEXT NOT NULL | Content hash for deduplication |
| `qdrant_point_id` | TEXT | UUID5 of the corresponding Qdrant point |
| `created_at` | TIMESTAMPTZ | Record creation |
| `updated_at` | TIMESTAMPTZ | Last update |

**Unique constraint:** `(chunk_type, source_ref_type, source_ref_code, content_sha256)`  
**Indexes:**
- `(patient_ref_code, chunk_type, date DESC)`
- `(source_ref_type, source_ref_code)`

#### Table: `patient_facts`

Personalization memory extracted from chat interactions — not clinical evidence.

| Column | Type | Description |
|--------|------|-------------|
| `fact_ref_code` | TEXT PK | `FACT:<patient>:<hash[:12]>` |
| `tenant_id` | TEXT DEFAULT 'default' | Tenant partition |
| `patient_ref_code` | TEXT NOT NULL FK→`patients` | Target patient |
| `fact_type` | TEXT NOT NULL | Enum: `adherence`, `communication`, `lifestyle`, `preference`, `goal`, `constraint`, `symptom_context`, `care_plan_preference` |
| `content` | TEXT NOT NULL | Raw fact text from conversation |
| `normalized_content` | TEXT | Canonicalized fact representation |
| `confidence` | NUMERIC [0-1] | Extraction confidence score |
| `source_type` | TEXT NOT NULL | `chat_message` or `fact_extractor_llm` |
| `source_ref_code` | TEXT NOT NULL | Reference to source message |
| `sensitivity` | TEXT DEFAULT 'normal' | `normal`, `medical`, `high` |
| `status` | TEXT DEFAULT 'active' | `active`, `expired`, `superseded` |
| `extracted_at` | TIMESTAMPTZ | When fact was first extracted |
| `last_seen_at` | TIMESTAMPTZ | When fact was last observed |
| `expires_at` | TIMESTAMPTZ | Optional TTL expiration |
| `created_by` | TEXT DEFAULT 'fact_extractor_llm' | Extraction method |
| `raw_payload` | JSONB DEFAULT '{}' | Full extraction payload for audit |

**Indexes:** `(patient_ref_code, status, last_seen_at DESC)`

#### Table: `chat_sessions`

Conversation session tracking.

| Column | Type | Description |
|--------|------|-------------|
| `session_ref_code` | TEXT PK | Session identifier |
| `tenant_id` | TEXT DEFAULT 'default' | Tenant partition |
| `patient_ref_code` | TEXT FK→`patients` | Optional patient context |
| `created_at` | TIMESTAMPTZ | Session creation timestamp |

#### Table: `chat_messages`

Individual chat messages within sessions.

| Column | Type | Description |
|--------|------|-------------|
| `message_ref_code` | TEXT PK | `MSG:<hash[:16]>` |
| `session_ref_code` | TEXT NOT NULL FK→`chat_sessions` | Session membership |
| `patient_ref_code` | TEXT FK→`patients` | Optional patient context |
| `role` | TEXT NOT NULL | `user` or `assistant` |
| `content` | TEXT NOT NULL | Message content |
| `created_at` | TIMESTAMPTZ | Message timestamp |

---

### 3.2 Neo4j — Clinical Graph Projection

**Purpose:** Graph relationships, patient timelines, structured query paths, and personalization memory.

#### Constraints (defined in `schemas/neo4j_constraints.cypher`)

| Constraint | Type | Target | Description |
|------------|------|--------|-------------|
| `patient_ref_code_unique` | UNIQUE | `Patient.ref_code` | Enforce unique patient |
| `encounter_ref_code_unique` | UNIQUE | `Encounter.ref_code` | Enforce unique encounter |
| `doctor_ref_code_unique` | UNIQUE | `Doctor.ref_code` | Enforce unique doctor |
| `facility_code_unique` | UNIQUE | `Facility.code` | Enforce unique facility |
| `lab_panel_ref_code_unique` | UNIQUE | `LabPanel.ref_code` | Enforce unique lab panel |
| `lab_observation_ref_code_unique` | UNIQUE | `LabObservation.ref_code` | Enforce unique lab observation |
| `lab_test_concept_name_unique` | UNIQUE | `LabTestConcept.canonical_name` | Canonical lab test concept |
| `imaging_study_ref_code_unique` | UNIQUE | `ImagingStudy.ref_code` | Enforce unique imaging study |
| `imaging_finding_ref_code_unique` | UNIQUE | `ImagingFinding.ref_code` | Enforce unique finding |
| `body_structure_name_unique` | UNIQUE | `BodyStructure.name` | Unique body structure |
| `prescription_ref_code_unique` | UNIQUE | `Prescription.ref_code` | Enforce unique prescription |
| `medication_order_ref_code_unique` | UNIQUE | `MedicationOrder.ref_code` | Enforce unique order |
| `drug_concept_name_unique` | UNIQUE | `DrugConcept.canonical_name` | Canonical drug concept |
| `diagnosis_mention_ref_code_unique` | UNIQUE | `DiagnosisMention.ref_code` | Enforce unique mention |
| `condition_concept_name_unique` | UNIQUE | `ConditionConcept.canonical_name` | Canonical condition |
| `fact_ref_code_unique` | UNIQUE | `FactNode.ref_code` | Enforce unique fact node |

#### Node Types and Properties

| Node Label | Key Properties | Source |
|------------|---------------|--------|
| `Patient` | `ref_code` | From examination JSON |
| `Encounter` | `ref_code`, `patient_ref_code`, `date` | `examination_ref_code` + date |
| `Doctor` | `ref_code` | `examined_by` code |
| `Facility` | `code` | `site_code` |
| `LabPanel` | `ref_code`, `patient_ref_code` | `test_ref_code` |
| `LabObservation` | `ref_code`, `patient_ref_code`, `canonical_name`, `date`, `abnormal_flag` | Individual test item |
| `LabTestConcept` | `ref_code`, `canonical_name` | `action_name` or `action_code` (normalized) |
| `ImagingStudy` | `ref_code`, `patient_ref_code` | `image_analyse_ref_code` |
| `ImagingFinding` | `ref_code`, `patient_ref_code`, `examination_ref_code`, `canonical_name`, `raw_summary`, `raw_request` | Derived from imaging summary/request |
| `BodyStructure` | `ref_code`, `canonical_name` | Derived from imaging context |
| `Prescription` | `ref_code`, `patient_ref_code` | `drug_ref_code` |
| `MedicationOrder` | `ref_code`, `patient_ref_code` | `drug_item_ref_code` |
| `DrugConcept` | `ref_code`, `canonical_name` | `supplies_name` or `supplies_code` (normalized) |
| `DiagnosisMention` | `ref_code`, `patient_ref_code`, `examination_ref_code`, `text` | Extracted from exam narrative fields |
| `ConditionConcept` | `ref_code`, `canonical_name`, `raw_text` | Normalized diagnosis text |
| `FactNode` | `ref_code`, `patient_ref_code`, `fact_type`, `content`, `normalized_content`, `confidence`, `source_type`, `source_ref_code`, `sensitivity`, `status` | Extracted from chat via LLM |

#### Relationship Types

| Relationship | From | To | Purpose |
|-------------|------|----|---------|
| `HAS_ENCOUNTER` | `Patient` | `Encounter` | Patient → visit |
| `NEXT_ENCOUNTER` | `Encounter` | `Encounter` | Chronological encounter chain |
| `HAS_LAB_PANEL` | `Encounter` | `LabPanel` | Visit → ordered lab panel |
| `HAS_OBSERVATION` | `LabPanel` | `LabObservation` | Panel → individual test result |
| `OF_TEST` | `LabObservation` | `LabTestConcept` | Test result → canonical concept |
| `HAS_IMAGING` | `Encounter` | `ImagingStudy` | Visit → imaging study |
| `HAS_FINDING` | `ImagingStudy` | `ImagingFinding` | Study → finding |
| `INVOLVES_BODY_STRUCTURE` | `ImagingFinding` | `BodyStructure` | Finding → body part |
| `HAS_PRESCRIPTION` | `Encounter` | `Prescription` | Visit → prescription |
| `CONTAINS` | `Prescription` | `MedicationOrder` | Prescription → individual drug |
| `OF_DRUG` | `MedicationOrder` | `DrugConcept` | Order → drug concept |
| `HAS_DIAGNOSIS` | `Encounter` | `DiagnosisMention` | Visit → diagnosis mention |
| `OF_CONDITION` | `DiagnosisMention` | `ConditionConcept` | Mention → canonical condition |
| `HAS_FACT` | `Patient` | `FactNode` | Patient → personalization fact |

#### Indexes

| Index | Target |
|-------|--------|
| `encounter_patient_date` | `Encounter` ON `(patient_ref_code, date)` |
| `lab_observation_patient_test_date` | `LabObservation` ON `(patient_ref_code, canonical_name, date)` |
| `factnode_patient_status` | `FactNode` ON `(patient_ref_code, status)` |

---

### 3.3 Qdrant — Hybrid Retrieval Index

**Collection name:** `clinical_chunks`  
**Purpose:** Fast approximate nearest-neighbor search with hybrid dense+sparse retrieval  

#### Vector Configuration

| Parameter | Value |
|-----------|-------|
| **Dense vector size** | Detected at init from embedding service (default 768 for BGE-M3) |
| **Distance metric** | Cosine |
| **Sparse vectors** | Enabled (`sparse` key) for hybrid retrieval |

#### Payload Schema

Only these 10 fields are stored in Qdrant payload — no full clinical text:

| Field | Type | Description |
|-------|------|-------------|
| `tenant_id` | keyword | Multi-tenant partition |
| `patient_ref_code` | keyword | Patient filter |
| `chunk_ref_code` | keyword | Foreign key to PostgreSQL `clinical_chunks` |
| `chunk_type` | keyword | Chunk type filter |
| `date` | datetime/keyword | Date filter (yyyy-mm-dd) |
| `source_ref_type` | keyword | Source entity type filter |
| `source_ref_code` | keyword | Source entity reference |
| `parent_ref_code` | keyword (nullable) | Parent reference |
| `examination_ref_code` | keyword (nullable) | Encounter reference |
| `is_abnormal` | bool | Abnormal filter |

#### Forbidden in Payload

These fields must NEVER appear in Qdrant payload by default:
- `full_text`, `text_for_llm`, `raw_json`
- `diagnose_raw`, `summary_raw`
- `lab_values_full`, `drug_uses_full`

#### Point ID

Deterministic UUID5: `uuid.uuid5(NAMESPACE_DNS, f"{tenant_id}:{chunk_ref_code}")`  
This ensures the same chunk always maps to the same Qdrant point across re-ingestions.

#### Indexed Payload Fields

All 10 payload fields are indexed as keyword/bool for fast filtered search.

#### Hybrid Search

1. Dense vector + sparse vector search fused
2. Results filtered by `patient_ref_code` and optionally `chunk_type`
3. Return: `chunk_ref_code`, `score`, `payload`
4. Full text fetched from PostgreSQL using `chunk_ref_code` before reranking

---

## 4. Chunk System

Chunks are schema-aware, domain-aligned text units — NOT arbitrary token windows.

### Chunk Types (defined in `schemas/chunk_contracts.yaml`)

| # | Chunk Type | Source Entity | Created When | Purpose |
|---|-----------|--------------|--------------|---------|
| 1 | `encounter_overview` | Examination | Always per encounter | Single-encounter summary for retrieval |
| 2 | `clinical_note` | Examination | When narrative fields (pathological, medical_history, diagnose, summary, note) are non-empty | Free-text clinical narrative |
| 3 | `lab_panel` | Test (Lab Panel) | Per panel | Whole panel with all contained test items |
| 4 | `lab_item_abnormal` | Test Item | When abnormal_flag=true or qualitative positive | Individual abnormal lab result |
| 5 | `imaging_report` | Image Analysis | Per imaging report | Imaging/procedure findings |
| 6 | `prescription` | Drug (Prescription) | Per prescription | Full prescription + notes |
| 7 | `drug_item` | Drug Item | Always per drug item (if use-case requires individual lookup) | Single medication order with dose/use |
| 8 | `condition_timeline` | Derived (cross-encounter) | After graph build, not during single parse | Generated timeline summary |
| 9 | `memory_fact` | Fact (personalization) | Optional, when fact volume becomes large | Semantic retrieval of memory facts |

### Chunk Generation Logic (`src/clinical_rag/chunks.py`)

**Chunk ref code format:** `CHK:<patient_ref_code>:<chunk_type>:<source_ref_code>:<sha256hash[:12]>`

#### `encounter_overview`

```
Text: "Encounter {examination_ref_code} for patient {patient_ref_code}
       on {date_of_examination}. {pathological} | {medical_history} |
       {diagnose} | {summary} | {note}. BP={blood_pressure};
       BMI={bmi}; weight={weight}; height={height}"
```

- `is_abnormal`: false
- Always created (1 per examination)

#### `clinical_note`

```
Text: Concatenation of non-empty narrative fields joined by " | "
```

- Created only when at least one narrative field is non-empty
- `is_abnormal`: false

#### `lab_panel`

```
Text: "Lab panel {test_ref_code} {action_name}:
       {item1.action_name}: {item1.results} {unit} (normal {normal});
       {item2.action_name}: {item2.results} {unit} (normal {normal}); ..."
```

- `is_abnormal`: true if ANY child lab item has abnormal_flag=true
- Must not discard units or normal ranges in `text_for_llm`

#### `lab_item_abnormal`

```
Text: "Abnormal lab {action_name}: {results} {unit}; normal {normal_value};
       direction {abnormal_direction}"
```

- Created only when abnormal_flag=true
- `is_abnormal`: true

#### `imaging_report`

```
Text: "Imaging {image_analyse_ref_code} {request}: {summary}"
```

- `is_abnormal`: false (determined by content, not automatically flagged)

#### `prescription`

```
Text: "Prescription {drug_ref_code}: {notes};
       {supplies_name}: {quantity} {unit_name} {uses}; ..."
```

#### `drug_item`

```
Text: "Drug order {drug_item_ref_code}: {supplies_name};
       quantity {quantity} {unit_name}; uses {uses}"
```

### Dual Text Fields

Each chunk has TWO text fields (both stored in PostgreSQL, neither in Qdrant):

| Field | Content | Used For |
|-------|---------|----------|
| `text_for_embedding` | Same as `text_for_llm` in current implementation | Embedding generation for Qdrant |
| `text_for_llm` | Full clinical narrative with all context | LLM consumption after reranking |

### Qdrant Query Flow (post-retrieval)

```
Qdrant search → chunk_ref_code + score
       ↓
PostgreSQL fetch by chunk_ref_code → text_for_llm
       ↓
Reranker (LLM-based) → reranked with preserved chunk_ref_codes
       ↓
Answer synthesis with full text
```

---

## 5. Graph Model

### Visual Node-Relationship Diagram

```
┌─────────┐
│ Patient │─────────────────────────────────────────────────────┐
└────┬────┘                                                     │
     │                                                          │
     │ HAS_ENCOUNTER                                            │
     ▼                                                          │
┌──────────┐     NEXT_ENCOUNTER     ┌──────────┐               │
│ Encounter│──────────────────────▶ │ Encounter│               │
└────┬─────┘                       └──────────┘                │
     │                                                          │
     │  ┌──────────┬──────────────┬──────────────┬───────────┐  │
     │  │          │              │              │           │  │
     ▼  ▼          ▼              ▼              ▼           ▼  │
┌────────┐ ┌──────────┐ ┌────────────┐ ┌────────────┐ ┌────────┐
│LabPanel│ │Imaging   │ │Prescription│ │Diagnosis   │ │Doctor/ │
│        │ │ Study    │ │            │ │Mention     │ │Facility│
└───┬────┘ └────┬─────┘ └─────┬──────┘ └─────┬──────┘ └────────┘
    │           │              │              │
    │           │              │              │
    ▼           ▼              ▼              ▼
┌────────┐ ┌────────┐ ┌─────────────┐ ┌──────────────────┐
│Lab     │ │Imaging │ │Medication   │ │ConditionConcept  │
│Observ. │ │Finding │ │Order        │ │                  │
└───┬────┘ └───┬────┘ └──────┬──────┘ └──────────────────┘
    │          │             │
    ▼          ▼             ▼
┌────────┐ ┌───────────┐ ┌────────┐
│LabTest │ │Body       │ │Drug    │
│Concept │ │Structure  │ │Concept │
└────────┘ └───────────┘ └────────┘

┌────────────┐
│  FactNode  │ ◀────── HAS_FACT ────── Patient
└────────────┘
```

### Detailed Paths

#### Lab Query Path
```
Patient -[:HAS_ENCOUNTER]-> Encounter -[:HAS_LAB_PANEL]-> LabPanel
  -[:HAS_OBSERVATION]-> LabObservation -[:OF_TEST]-> LabTestConcept
```

#### Imaging Query Path
```
Patient -[:HAS_ENCOUNTER]-> Encounter -[:HAS_IMAGING]-> ImagingStudy
  -[:HAS_FINDING]-> ImagingFinding -[:INVOLVES_BODY_STRUCTURE]-> BodyStructure
```

#### Medication Query Path
```
Patient -[:HAS_ENCOUNTER]-> Encounter -[:HAS_PRESCRIPTION]-> Prescription
  -[:CONTAINS]-> MedicationOrder -[:OF_DRUG]-> DrugConcept
```

#### Diagnosis Query Path
```
Patient -[:HAS_ENCOUNTER]-> Encounter -[:HAS_DIAGNOSIS]-> DiagnosisMention
  -[:OF_CONDITION]-> ConditionConcept
```

#### Timeline Path
```
Encounter -[:NEXT_ENCOUNTER]-> Encounter (chronological chain)
```

#### Personalization Path
```
Patient -[:HAS_FACT]-> FactNode
```

---

## 6. Source Code Map

### Package: `src/clinical_rag/`

```
src/clinical_rag/
├── __init__.py              # Package marker
├── config.py                # Settings dataclass + env loading
├── models.py                # Core domain dataclasses
├── clients.py               # External service clients (OpenAI, Qdrant, Neo4j, Langflow)
├── parser.py                # JSON parsing → ParsedClinicalFile
├── normalizer.py            # Entity normalization (dates, vitals, numbers)
├── abnormal.py              # Lab abnormal detection logic
├── chunks.py                # Schema-aware chunk builder
├── qdrant_payload.py        # Qdrant payload builder + point ID generator
├── neo4j_mapper.py          # Graph projection builder
├── postgres_repo.py         # PostgreSQL repository (all CRUD)
├── ingestion.py             # IngestionService orchestrator
├── ingest_directory.py      # CLI entry point for batch ingestion
├── init_system.py           # System initialization (schemas, constraints, collection)
├── router.py                # Deterministic query router
├── retrieval.py             # In-memory chunk store for test/fallback
├── query_pipeline.py        # QueryPipeline orchestrator
├── prompting.py             # Answer section synthesis
├── facts.py                 # Fact candidate extraction
├── langflow_contracts.py    # Component contract loader
└── api.py                   # FastAPI application factory + endpoints
```

### File Details

#### `models.py` — Domain Models

Core dataclasses shared across all modules:

| Class | Type | Purpose |
|-------|------|---------|
| `ParsedExam` | Frozen | Single parsed examination reference |
| `ParsedClinicalFile` | Frozen | Root parsed file: filename + raw_json + examination list |
| `AbnormalResult` | Mutable | Abnormal detection result (flag + direction + reason) |
| `NormalizedExam` | Mutable | Normalized encounter with parsed vitals |
| `ImageReport` | Mutable | Normalized imaging report |
| `LabPanel` | Mutable | Normalized lab panel |
| `LabItem` | Mutable | Normalized lab test result |
| `Prescription` | Mutable | Normalized prescription |
| `DrugItem` | Mutable | Normalized drug item |
| `NormalizedClinicalBundle` | Mutable | Full collection of all normalized entities for one patient |
| `ClinicalChunk` | Frozen | A single chunk with all metadata |
| `RankedClinicalChunk` | Frozen | Chunk with a relevance score |
| `RoutePlan` | Frozen | Query routing decision |
| `FactCandidate` | Frozen | Candidate personalization fact extracted from chat |

#### `parser.py` — JSON Parsing

| Function | Purpose |
|----------|---------|
| `parse_clinical_json(file_bytes, filename)` → `ParsedClinicalFile` | Decodes JSON (with utf-8-sig handling), validates required fields (`patient_ref_code`, `examination_ref_code`), returns a document of `ParsedExam` objects |

**Key behaviors:**
- Accepts root object (wraps in array) or root array
- Preserves full raw payload in each exam
- Raises `ParserError` on invalid JSON or missing required fields

#### `normalizer.py` — Entity Normalization

| Function | Purpose |
|----------|---------|
| `normalize_exam(exam)` → `NormalizedExam` | Normalize a single examination with parsed vitals |
| `normalize_bundle(parsed)` → `NormalizedClinicalBundle` | Orchestrate full normalization across all entities |
| `blank_to_none(value)` | Convert empty strings to None |
| `parse_number(value)` | Parse scientific notation, percent, decimal numbers |
| `parse_quantity(value)` | Alias for parse_number |
| `_parse_blood_pressure(value)` | Parse "130/82" → (systolic=130, diastolic=82) |

**Normalization transforms:**
- Blood pressure: `"130/82"` → `130` / `82`
- Numbers: `"5.8"` → `5.8`, `"62%"` → `62.0`, `"8.2 x 10²"` → `820.0`
- Superscript digits: `¹²³⁴⁵⁶⁷⁸⁹⁰` → `1234567890`
- Empty strings → None (for optional fields)

#### `abnormal.py` — Lab Abnormal Detection

| Function | Purpose |
|----------|---------|
| `detect_abnormal(result, normal_value)` → `AbnormalResult` | Compare lab result against normal range |

**Decision tree:**
1. If normal range is empty → `(null, "unknown", "normal range missing")`
2. If normal range is "ÂM TÍNH" (negative) → check for "DƯƠNG TÍNH" (positive)
3. Parse numeric range `"3.9 - 6.4"` → compare low/high
4. Parse operator bound `"> 80"` or `"≤ 5.0"` → compare with threshold
5. Unparseable normal range → `(null, "unknown", "normal range is unparseable")`

#### `chunks.py` — Chunk Builder

| Function | Purpose |
|----------|---------|
| `build_chunks(bundle)` → `list[ClinicalChunk]` | Generate all chunks from a normalized bundle |
| `_chunk(...)` → `ClinicalChunk` | Factory function for individual chunks |
| `_sha(text)` | SHA-256 hash for content addressing |

#### `qdrant_payload.py` — Qdrant Payload Builder

| Function / Constant | Purpose |
|---------------------|---------|
| `make_qdrant_point_id(tenant_id, chunk_ref_code)` → UUID5 string | Deterministic point ID generation |
| `build_qdrant_payload(chunk)` → dict | Build the 10-field minimal payload |
| `ALLOWED_QDRANT_PAYLOAD_FIELDS` | Set of allowed field names (enforcement list) |
| `QDRANT_POINT_NAMESPACE` | UUID5 namespace (DNS UUID) |

#### `neo4j_mapper.py` — Graph Projection Builder

| Class / Function | Purpose |
|-----------------|---------|
| `GraphProjection` | Container for nodes + relationships |
| `build_graph_projection(bundle)` → `GraphProjection` | Build complete graph from normalized bundle |
| `_node(label, **properties)` | Node factory |
| `_rel(start_ref, rel_type, end_ref)` | Relationship factory |
| `_clean_text(value)` → str | Normalize whitespace |
| `_normalized_concept(value)` | Lower-case normalized concept name |
| `_concept_ref(prefix, concept)` | Hash-based concept reference code |
| `_diagnosis_texts(raw_payload)` | Extract diagnosis narratives from raw payload |
| `_imaging_text(*values)` | Concatenate imaging text fields |

#### `postgres_repo.py` — PostgreSQL Repository

| Method | Purpose |
|--------|---------|
| `health()` | Connection health check |
| `save_raw_file(...)` | Insert/update raw_clinical_files |
| `create_ingestion_run(...)` | Create ingestion run record |
| `update_ingestion_run(...)` | Update run status + counters |
| `get_ingestion_run(ref_code)` | Fetch run record |
| `upsert_normalized_bundle(bundle, file_ref_code)` | Bulk upsert all normalized entities (patients, examinations, image_reports, lab_panels, lab_items, prescriptions, drug_items) |
| `upsert_chunks(chunks)` | Insert/update clinical_chunks |
| `fetch_chunks(chunk_ref_codes)` | Bulk fetch chunks by ref codes |
| `latest_graph_evidence(patient_ref_code, route_plan)` | Fallback structured retrieval from PostgreSQL |
| `active_facts(patient_ref_code)` | Get active personalization facts |
| `upsert_patient_facts(facts)` | Insert/update patient facts |
| `save_chat_message(session, patient, role, content)` → message_ref | Persist chat message |

#### `clients.py` — External Service Clients

| Class | Purpose | Key Methods |
|-------|---------|-------------|
| `OpenAIEmbeddingClient` | Embedding API client | `embed_texts(texts)` → `list[list[float]]`, `detect_dimension()` |
| `OpenAILLMClient` | LLM chat completion client | `complete_text(system, user)` → `str`, `complete_json(system, user)` → `dict` |
| `QdrantClient` | Qdrant HTTP client | `ensure_collection(size)`, `upsert_chunks(chunks, embeddings)`, `search(query_vector, ...)` → `list[candidates]`, `health()` |
| `LangflowClient` | Langflow API client | `list_flows()`, `get_flow(flow_id)`, `run_flow(flow_id, inputs)` |
| `Neo4jClient` | Neo4j driver wrapper | `apply_constraints(cypher)`, `upsert_graph(graph)`, `upsert_fact_nodes(facts)`, `health()`, `close()` |

**Neo4jClient security:** Whitelists allowed graph labels (14 types) and relationship types (14 types) to prevent Cypher injection.

#### `ingestion.py` — Ingestion Orchestrator

| Class | Method | Purpose |
|-------|--------|---------|
| `IngestionService` | `ingest_file(file_bytes, filename)` | Process a single file through the full pipeline |
| `IngestionService` | `ingest_directory(directory)` | Batch-process all .json files in a directory |

**Ingestion step sequence:**
1. Compute content hash
2. Parse JSON → `ParsedClinicalFile`
3. Save raw file to PostgreSQL
4. Create ingestion run (status: processing)
5. Normalize → `NormalizedClinicalBundle`
6. Upsert normalized entities to PostgreSQL
7. Build graph projection → upsert to Neo4j
8. Build chunks
9. Upsert chunks to PostgreSQL
10. Embed chunk texts
11. Ensure Qdrant collection exists
12. Upsert chunks + embeddings to Qdrant
13. Update ingestion run with counters (status: succeeded)

#### `router.py` — Query Router

| Function | Purpose |
|----------|---------|
| `route_query(user_query, patient_ref_code, chat_context)` → `RoutePlan` | Deterministic routing based on keyword matching |
| `_entities(query)` | Extract known medical test entities |

**Route intents:**
| Intent | Trigger Keywords | retrieval strategy |
|--------|-----------------|-------------------|
| `lab` | hba1c, xét nghiệm, lab, chỉ số, men gan, alt, ast, ggt | Neo4j + Qdrant (lab_panel, lab_item_abnormal) |
| `medication` | thuốc, đơn, toa, medication | Neo4j (timeline) |
| `memory_personalized` | cá nhân, nhớ, tôi thường, phù hợp | Neo4j + Qdrant (encounter_overview, memory_fact) |
| `timeline` | tóm tắt, tình trạng, bệnh gan, hình ảnh, siêu âm, fibroscan | Neo4j + Qdrant + HyDE |
| `general_rag` | (fallback) | Qdrant + HyDE (encounter_overview, clinical_note) |

#### `query_pipeline.py` — Query Orchestrator

| Method | Purpose |
|--------|---------|
| `answer(query, patient_ref_code, session_ref_code)` → `dict` | End-to-end query execution |
| `_route(query, patient_ref_code)` → `RoutePlan` | Routing (deterministic + LLM enrichment) |
| `_generate_hyde(query, route)` → `str` | HyDE generation (broad queries only) |
| `_extract_facts(patient_ref_code, query, session_ref_code)` → `list[FactCandidate]` | Online fact extraction from query |
| `_rank(query, chunks)` → `list[RankedClinicalChunk]` | LLM-based reranking |
| `_generate_answer(query, clinical_lines, structured_lines, memory_lines, interpretation)` → `str` | Final answer synthesis |

**Answer response structure:**
```json
{
  "answer": "string (formatted answer with sections)",
  "route_plan": { ... },
  "evidence": [ "ranked chunks + graph evidence" ],
  "memory_used": [ "active patient facts" ],
  "flow_id": null,
  "new_facts": [ "facts extracted from this query" ]
}
```

#### `prompting.py` — Answer Synthesis

| Function | Purpose |
|----------|---------|
| `synthesize_answer_sections(clinical_evidence, structured_measurements, personalization_memory, model_interpretation)` | Builds structured answer from 4 sections when LLM is unavailable |

#### `facts.py` — Fact Extraction

| Function | Purpose |
|----------|---------|
| `extract_fact_candidates(patient_ref_code, chat_messages)` | Rule-based extraction (quên thuốc, preferences, tránh rượu) |
| `fact_candidates_from_llm_json(patient_ref_code, payload, source_ref_code)` | Parse LLM JSON output into fact candidates |
| `ALLOWED_FACT_TYPES` | Set: adherence, communication, lifestyle, preference, goal, constraint, symptom_context, care_plan_preference |

#### `config.py` — Settings

`Settings` dataclass with 28 configurable parameters, all loaded from environment variables. Defaults point to Docker Compose service names.

#### `init_system.py` — System Initialization

| Function | Purpose |
|----------|---------|
| `build_init_plan(repo_root)` → `InitPlan` | Determine paths for schema files |
| `initialize_system(settings, repo_root)` → `InitPlan` | Apply PostgreSQL DDL, create Neo4j constraints, detect embedding dimensions, create Qdrant collection |
| `main()` | CLI entry point (`python -m clinical_rag.init_system`) |

#### `api.py` — FastAPI Application

See [§10 API Endpoints](#10-api-endpoints).

---

## 7. Ingestion Pipeline

### Step-by-Step Flow

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         INGESTION PIPELINE                              │
│                                                                         │
│  JSON File                                                              │
│     │                                                                   │
│     ▼                                                                   │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │  1. PARSE                                                        │   │
│  │  • Decode JSON (utf-8-sig)                                       │   │
│  │  • Validate required fields (patient_ref_code, exam_ref_code)    │   │
│  │  • Preserve raw payload per examination                          │   │
│  │  • Output: ParsedClinicalFile                                    │   │
│  └──────────────────────────────────────────────────────────────────┘   │
│     │                                                                   │
│     ▼                                                                   │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │  2. SAVE RAW FILE TO POSTGRESQL                                  │   │
│  │  • INSERT INTO raw_clinical_files                                 │   │
│  │  • Create ingestion_run with status='processing'                  │   │
│  └──────────────────────────────────────────────────────────────────┘   │
│     │                                                                   │
│     ▼                                                                   │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │  3. NORMALIZE                                                     │   │
│  │  • Parse blood pressure → systolic/diastolic                     │   │
│  │  • Parse numeric values (scientific notation, percentages)       │   │
│  │  • Convert empty strings → None                                  │   │
│  │  • Detect abnormal lab values                                    │   │
│  │  • Output: NormalizedClinicalBundle                              │   │
│  │    (NormalizedExam[], ImageReport[], LabPanel[], LabItem[],      │   │
│  │     Prescription[], DrugItem[])                                  │   │
│  └──────────────────────────────────────────────────────────────────┘   │
│     │                                                                   │
│     ├─────────────────────────────────────────────────────────────┐     │
│     ▼                                                             ▼     │
│  ┌─────────────────────────────────────┐  ┌──────────────────────────┐  │
│  │  4. UPSERT NORMALIZED TO POSTGRESQL │  │  5. BUILD & UPSERT CHUNKS│  │
│  │  • patients (ON CONFLICT UPDATE)    │  │  • encounter_overview    │  │
│  │  • examinations (ON CONFLICT)       │  │  • clinical_note (if any)│  │
│  │  • image_reports (ON CONFLICT)      │  │  • lab_panel (per panel) │  │
│  │  • lab_panels (ON CONFLICT)         │  │  • lab_item_abnormal (if)│  │
│  │  • lab_items (ON CONFLICT)          │  │  • imaging_report (each) │  │
│  │  • prescriptions (ON CONFLICT)      │  │  • prescription (per rx) │  │
│  │  • drug_items (ON CONFLICT)         │  │  • drug_item (each item) │  │
│  └─────────────────────────────────────┘  │  • ClinicalChunk[]      │  │
│                                           └──────────┬───────────────┘  │
│                                                      │                   │
│  ┌─────────────────────────────────────────────┐     │                   │
│  │  6. BUILD & UPSERT NEO4J GRAPH              │     │                   │
│  │  • Patient → Encounter → LabPanel...        │     │                   │
│  │  • GraphProjection {nodes, relationships}   │     │                   │
│  │  • MERGE semantics via ref_code             │     │                   │
│  └─────────────────────────────────────────────┘     │                   │
│                                                      │                   │
│                                                      ▼                   │
│                                           ┌──────────────────────────┐  │
│                                           │  7. UPSERT CHUNKS TO PG  │  │
│                                           │  • clinical_chunks table │  │
│                                           │  • chunk_ref_code + text │  │
│                                           └──────────┬───────────────┘  │
│                                                      │                   │
│                                                      ▼                   │
│                                           ┌──────────────────────────┐  │
│                                           │  8. EMBEDDING            │  │
│                                           │  • text_for_embedding →  │  │
│                                           │    OpenAI-compatible API │  │
│                                           │  • Output: list[vectors] │  │
│                                           └──────────┬───────────────┘  │
│                                                      │                   │
│                                                      ▼                   │
│                                           ┌──────────────────────────┐  │
│                                           │  9. UPSERT TO QDRANT     │  │
│                                           │  • Ensure collection     │  │
│                                           │  • Build minimal payload │  │
│                                           │  • Point ID = UUID5      │  │
│                                           │  • UPSERT points         │  │
│                                           └──────────┬───────────────┘  │
│                                                      │                   │
│                                                      ▼                   │
│                                           ┌──────────────────────────┐  │
│                                           │  10. FINALIZE            │  │
│                                           │  • Update ingestion_run  │  │
│                                           │    status='succeeded'    │  │
│                                           │  • Log counters          │  │
│                                           └──────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────┘
```

### Idempotency

- All INSERTs use `ON CONFLICT DO UPDATE` with stable ref codes
- Content hashes (SHA-256) detect changes
- Same file + same content = same ref codes = no duplicates
- Qdrant point IDs are deterministic UUID5

### Failure Handling

- Parse fails → catch exception → save raw file with error status → update run as failed
- Any step fails → update ingestion_run with `status='failed'` and `error_message`
- Partial writes are detectable by examining counters

### Counters per Ingestion Run

```json
{
  "encounters": 13,
  "lab_panels": 47,
  "lab_items": 134,
  "image_reports": 17,
  "prescriptions": 5,
  "drug_items": 9,
  "chunks": 225,
  "qdrant_upserts": 225,
  "neo4j_nodes": 318,
  "neo4j_relationships": 412
}
```

---

## 8. Query Pipeline

### End-to-End Query Flow

```
┌─────────────────────────────────────────────────────────────────────────┐
│                          QUERY PIPELINE                                 │
│                                                                         │
│  User Query: "Tóm tắt tình trạng bệnh gan"                             │
│     │                                                                   │
│     ▼                                                                   │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │  1. ROUTER                                                       │   │
│  │  • Deterministic: check keywords (tóm tắt, bệnh gan → timeline) │   │
│  │  • LLM enrichment: extract entities, refine intent               │   │
│  │  • Output: RoutePlan {                                          │   │
│  │      intent: "timeline",                                         │   │
│  │      use_neo4j: true, use_qdrant: true, use_hyde: true,         │   │
│  │      chunk_types: ["encounter_overview", "imaging_report", ...],│   │
│  │      prompt_name: "condition_timeline_prompt"                   │   │
│  │    }                                                             │   │
│  └──────────────────────────────────────────────────────────────────┘   │
│     │                                                                   │
│     ├───────────────────────┬───────────────────────┐                   │
│     ▼                       ▼                       ▼                   │
│  ┌──────────────┐  ┌────────────────┐  ┌─────────────────────┐         │
│  │ 2a. NEO4J    │  │ 2b. HyDE       │  │ 2c. MEMORY FACTS   │         │
│  │ Graph        │  │ Generator      │  │ (if patient_ref)   │         │
│  │ Retrieval    │  │ (if use_hyde)  │  │                    │         │
│  │              │  │                │  │ • Fetch active      │         │
│  │ • Latest labs │  │ • Generate    │  │   patient_facts     │         │
│  │ • Encounters │  │   hypothetical │  │   from PostgreSQL   │         │
│  │ • Medications│  │   clinical doc │  │ • Mark for answer   │         │
│  │ • Timelines  │  │ • NOT for exact│  │   section separation│         │
│  │              │  │   ref queries  │  │                    │         │
│  └──────┬───────┘  └───────┬────────┘  └─────────┬──────────┘         │
│         │                  │                      │                     │
│         │                  ▼                      │                     │
│         │         ┌────────────────┐              │                     │
│         │         │ 3. EMBEDDING   │              │                     │
│         │         │ • Embed HyDE   │              │                     │
│         │         │   text (or     │              │                     │
│         │         │   original q)  │              │                     │
│         │         │ • Query vector │              │                     │
│         │         └───────┬────────┘              │                     │
│         │                 │                       │                     │
│         │                 ▼                       │                     │
│         │         ┌────────────────┐              │                     │
│         │         │ 4. QDRANT      │              │                     │
│         │         │ Hybrid Search  │              │                     │
│         │         │ • Filter by    │              │                     │
│         │         │   patient_ref  │              │                     │
│         │         │ • Filter by    │              │                     │
│         │         │   chunk_type   │              │                     │
│         │         │ • Results:     │              │                     │
│         │         │   chunk_ref+   │              │                     │
│         │         │   score        │              │                     │
│         │         └───────┬────────┘              │                     │
│         │                 │                       │                     │
│         └─────────┬───────┘───────────────────────┘                     │
│                   ▼                                                     │
│         ┌──────────────────────────────────────────────────┐            │
│         │  5. POSTGRESQL CHUNK FETCH                       │            │
│         │  • SELECT * FROM clinical_chunks                 │            │
│         │    WHERE chunk_ref_code = ANY(refs)              │            │
│         │  • Full text_for_llm retrieved for each ref      │            │
│         │  • Fallback: in-memory or Qdrant point text      │            │
│         └───────────────────────┬──────────────────────────┘            │
│                                 │                                      │
│                                 ▼                                       │
│         ┌──────────────────────────────────────────────────┐            │
│         │  6. LLM RERANKER                                 │            │
│         │  • Sends each chunk's text_for_llm[:500] to LLM  │            │
│         │  • LLM returns JSON: [{chunk_ref_code, score,    │            │
│         │    reason}, ...]                                 │            │
│         │  • Sorted by score descending                    │            │
│         │  • Fallback: original order with null scores     │            │
│         └───────────────────────┬──────────────────────────┘            │
│                                 │                                      │
│                                 ▼                                       │
│         ┌──────────────────────────────────────────────────┐            │
│         │  7. ANSWER SYNTHESIS                             │            │
│         │                                                  │            │
│         │  Build evidence sections:                        │            │
│         │  • Clinical evidence: graph_evidence[0..N] +     │            │
│         │    ranked_chunks[0..4].text_for_llm              │            │
│         │  • Structured measurements: graph evidence dicts │            │
│         │  • Memory: active patient_facts                  │            │
│         │  • Interpretation: simple description             │            │
│         │                                                  │            │
│         │  If answer_llm available:                        │            │
│         │    → LLM generates structured answer             │            │
│         │  Else: → synthesize_answer_sections()            │            │
│         └───────────────────────┬──────────────────────────┘            │
│                                 │                                      │
│                                 ▼                                       │
│         ┌──────────────────────────────────────────────────┐            │
│         │  8. FACT EXTRACTION (online)                     │            │
│         │  • Extract facts from current query via LLM      │            │
│         │  • Validate fact_type against allowed types      │            │
│         │  • Upsert to PostgreSQL patient_facts            │            │
│         │  • Upsert to Neo4j FactNode                      │            │
│         │  • Return in new_facts[]                         │            │
│         └───────────────────────┬──────────────────────────┘            │
│                                 │                                      │
│                                 ▼                                       │
│         ┌──────────────────────────────────────────────────┐            │
│         │  9. PERSIST CHAT + RETURN                        │            │
│         │  • Save user + assistant messages to PostgreSQL   │            │
│         │  • Return: {answer, route_plan, evidence,        │            │
│         │    memory_used, flow_id, new_facts}              │            │
│         └──────────────────────────────────────────────────┘            │
└─────────────────────────────────────────────────────────────────────────┘
```

### Router Details

The router operates in two phases:

1. **Deterministic** (`router.route_query`): Keyword matching with fixed intent→plan mapping
2. **LLM-enriched** (`QueryPipeline._route`): If not an exact lab/drug/ref query, call LLM to refine the route plan while keeping deterministic defaults as fallback

### HyDE Rules

| Query Type | HyDE Behavior |
|------------|---------------|
| Exact ref codes, lab names, dates, drug names | NOT used (returns original query) |
| Broad semantic/narrative queries | Generates hypothetical clinical paragraph |
| Contains tokens: `ref`, `lab`, `drug`, `date`, `ngày`, `mã`, `code` | NOT used |

### Reranking

- **Input:** PostgreSQL `text_for_llm` (truncated to 500 chars)  
- **Method:** LLM ranks chunks and returns JSON `[{chunk_ref_code, score, reason}]`  
- **Fallback:** Original Qdrant order with null scores  
- **Output:** Chunks sorted by score descending, preserving `chunk_ref_code` references

### Answer Structure

Every answer is structured into 4 explicit sections:

1. **Clinical evidence** — Retrieved from Neo4j/PostgreSQL and Qdrant
2. **Structured measurements** — Lab values, vital signs, dates with exact numbers
3. **Personalization memory (not clinical evidence)** — Extracted facts
4. **Model interpretation** — Summary of what was found (or not found)

---

## 9. Langflow Custom Components

All components are thin wrappers around `clinical_rag.*` service modules.  
Business logic is NOT inside component classes — it is always importable and testable.

### Component Directory Structure

```
langflow/custom_components/
├── __init__.py              # Re-exports all components
├── base.py                  # ThinComponent base class + Langflow stubs
├── ingestion/
│   ├── __init__.py
│   ├── ingestion_parser.py  # ClinicalJsonParser
│   ├── normalizer.py        # Clinical Normalizer
│   ├── abnormal_detector.py # Abnormal Lab Detector
│   ├── chunk_builder.py     # Clinical Chunk Builder
│   ├── neo4j_graph.py       # Neo4j Clinical Graph Upserter
│   ├── qdrant_upserter.py   # Qdrant Clinical Chunks Upserter
│   ├── storage.py           # PostgresRawFileWriter, PostgresClinicalUpserter, PostgresChunkFetcher
│   └── embedder.py          # BgeM3Embedder
├── query/
│   ├── __init__.py
│   ├── query_router.py      # ClinicalQueryRouter
│   ├── retrievers.py        # PatientResolver, Neo4jClinicalRetriever, QdrantHybridRetriever
│   └── reranker.py          # PromptSelector
├── generation/
│   ├── __init__.py
│   ├── generation.py        # HyDEGenerator, AnswerSynthesizer
│   └── llm.py               # OpenAICompatibleChatModel (Langflow-native)
├── memory/
│   ├── __init__.py
│   ├── fact_memory.py       # FactExtractor
│   ├── fact_upserter.py     # FactNodeUpserter
│   └── retrievers.py        # FactMemoryRetriever
└── rerank/
    ├── __init__.py
    └── reranker.py           # NvidiaRerankComponent (Langflow-native)
```

### Component Catalog

#### Category: `Clinical RAG / Ingestion`

| Component | Input(s) | Output(s) | Wraps |
|-----------|----------|-----------|-------|
| `ClinicalJsonParser` | file_bytes (Data), filename (Str) | parsed_file (ParsedClinicalFile) | `clinical_rag.parser.parse_clinical_json` |
| `Clinical Normalizer` | parsed_file (Data) | normalized_bundle (NormalizedClinicalBundle) | `clinical_rag.normalizer.normalize_bundle` |
| `Abnormal Lab Detector` | normalized_bundle (Data) | normalized_bundle (Data) | `clinical_rag.abnormal.detect_abnormal` |
| `Clinical Chunk Builder` | normalized_bundle (Data) | chunks (list[ClinicalChunk]) | `clinical_rag.chunks.build_chunks` |
| `Neo4j Clinical Graph Upserter` | normalized_bundle (Data) | neo4j_upsert_report (dict) | `clinical_rag.neo4j_mapper.build_graph_projection` + `Neo4jClient.upsert_graph` |
| `Qdrant Clinical Chunks Upserter` | chunks (Data), embeddings (Data) | qdrant_upsert_report (dict) | `QdrantClient.ensure_collection` + `upsert_chunks` |
| `PostgresRawFileWriter` | parsed_file (Data) | file_ref_code (Str), ingestion_run_ref_code (Str) | `PostgresRepository.save_raw_file` + `create_ingestion_run` |
| `PostgresClinicalUpserter` | normalized_bundle (Data), ingestion_run_ref_code (Str) | postgres_upsert_report (dict) | `PostgresRepository.upsert_normalized_bundle` |

#### Category: `Clinical RAG / Embedding`

| Component | Input(s) | Output(s) | Wraps |
|-----------|----------|-----------|-------|
| `BgeM3Embedder` | texts (Data), mode (Str) | embeddings (list) | `OpenAIEmbeddingClient.embed_texts` |

#### Category: `Clinical RAG / Query`

| Component | Input(s) | Output(s) | Wraps |
|-----------|----------|-----------|-------|
| `ClinicalQueryRouter` | user_query (Str), patient_ref_code (Str?), chat_context (Data?) | route_plan (RoutePlan) | `clinical_rag.router.route_query` |
| `PatientResolver` | user_query (Str), explicit_patient_ref_code (Str?) | patient_ref_code (Str), confidence (float) | Simple passthrough |
| `Neo4jClinicalRetriever` | route_plan (Data) | graph_results (list) | `PostgresRepository.latest_graph_evidence` |
| `QdrantHybridRetriever` | route_plan (Data), query_text (Str), hyde_text (Str?) | candidates (list[dict]) | `OpenAIEmbeddingClient` + `QdrantClient.search` |
| `PromptSelector` | route_plan (Data) | prompt_template_name (Str), prompt_inputs (dict) | Returns `route_plan.prompt_name` |
| `PostgresChunkFetcher` | chunk_ref_codes (Data) | chunks (list[ClinicalChunk]) | `PostgresRepository.fetch_chunks` |

#### Category: `Clinical RAG / Generation`

| Component | Input(s) | Output(s) | Wraps |
|-----------|----------|-----------|-------|
| `HyDEGenerator` | user_query (Str), route_plan (Data) | hyde_text (Str) | `OpenAILLMClient.complete_text` |
| `AnswerSynthesizer` | user_query, route_plan, graph_results, ranked_chunks, memory_facts, prompt_template_name | answer (Str), citations (list) | `clinical_rag.prompting.synthesize_answer_sections` |

#### Category: `Clinical RAG / Memory`

| Component | Input(s) | Output(s) | Wraps |
|-----------|----------|-----------|-------|
| `FactExtractor` | patient_ref_code (Str), chat_messages (Data) | fact_candidates (list[FactCandidate]) | `OpenAILLMClient.complete_json` + `fact_candidates_from_llm_json` |
| `FactNodeUpserter` | fact_candidates (Data) | fact_upsert_report (dict) | `PostgresRepository.upsert_patient_facts` + `Neo4jClient.upsert_fact_nodes` |
| `FactMemoryRetriever` | patient_ref_code (Str) | memory_facts (list[dict]) | `PostgresRepository.active_facts` |

### Component Contract Rules (from `component_io_contracts.yaml`)

Every component must:
- Accept exactly its declared input types
- Return exactly its declared output types
- Perform only its declared responsibility
- NOT perform forbidden responsibilities (e.g., no DB writes in parser, no answer generation in retriever)
- Error explicitly on invalid inputs

### Langflow Flow Modes

The API can delegate queries/ingestion to Langflow flows:

```env
LANGFLOW_USE_FLOW_FOR_CHAT=true
LANGFLOW_CHAT_FLOW_ID=<flow_id>
LANGFLOW_USE_FLOW_FOR_INGEST=true
LANGFLOW_INGEST_FLOW_ID=<flow_id>
```

When enabled, the API calls `LangflowClient.run_flow(flow_id, payload)` instead of the internal pipeline.

---

## 10. API Endpoints

### Base URL: `http://localhost:8000`

### Health & Readiness

#### `GET /healthz`

Liveness check.

**Response:** `{"status": "ok"}`

#### `GET /readyz`

Readiness check — verifies PostgreSQL, Qdrant, and Neo4j connections.

**Response:**
```json
{
  "status": "ready",
  "checks": {
    "postgres": "ok",
    "qdrant": "ok",
    "neo4j": "ok"
  }
}
```

### Ingestion

#### `POST /api/v1/clinical-files/upload`

Upload a single clinical JSON file for ingestion.

**Request:** Multipart form-data with `file` field  
**Status:** 202 Accepted (or 500 on error)

**Response (internal mode):**
```json
{
  "file_ref_code": "FILE:abc123...",
  "ingestion_run_ref_code": "INGEST:abc123...",
  "patient_ref_code": "DR180001474",
  "status": "succeeded",
  "counters": {
    "encounters": 13,
    "lab_panels": 47,
    "lab_items": 134,
    "image_reports": 17,
    "prescriptions": 5,
    "drug_items": 9,
    "chunks": 225,
    "qdrant_upserts": 225,
    "neo4j_nodes": 318,
    "neo4j_relationships": 412
  }
}
```

**Response (Langflow mode):**
```json
{
  "status": "submitted",
  "flow_id": "...",
  "result": "..."
}
```

#### `POST /api/v1/clinical-files/ingest-directory`

Ingest all `.json` files in the configured `EXAMINATIONS_DIR`.

**Response:** `{"runs": [ ...ingestion results... ]}`

#### `GET /api/v1/ingestion-runs/{ingestion_run_ref_code}`

Get ingestion run status and counters.

**Response:** Ingestion run record (dict with all columns)

### Query

#### `POST /api/v1/chat/query`

Query the system about a patient.

**Request:**
```json
{
  "query": "Tóm tắt tình trạng bệnh gan",
  "patient_ref_code": "DR180001474",
  "session_ref_code": "optional-session-id"
}
```

**Response (internal mode):**
```json
{
  "answer": "Clinical evidence:\n...\n\nStructured measurements:\n...\n\nPersonalization memory:\n...\n\nModel interpretation:\n...",
  "route_plan": {
    "intent": "timeline",
    "patient_ref_code": "DR180001474",
    "time_scope": "all",
    "use_neo4j": true,
    "use_qdrant": true,
    "use_hyde": true,
    "chunk_types": ["encounter_overview", "imaging_report", "condition_timeline"],
    "prompt_name": "condition_timeline_prompt"
  },
  "evidence": [...],
  "memory_used": [...],
  "flow_id": null,
  "new_facts": [...]
}
```

**Response (Langflow mode):**
```json
{
  "answer": "...",
  "route_plan": {},
  "evidence": [],
  "memory_used": [],
  "flow_id": "..."
}
```

### Langflow Integration

#### `GET /api/v1/flows`

List Langflow flows.

**Response:** `{"status": "ok", "flows": [...]}` or `{"status": "not_configured", "flows": []}`

#### `GET /api/v1/flows/{flow_id}`

Get Langflow flow details.

#### `POST /api/v1/flows/{flow_id}/run`

Run a Langflow flow with arbitrary payload.

---

## 11. Prompt Templates

Located in `prompts/` directory.

### `router_schema_prompt.md`

Defines the JSON schema for LLM-enriched route plans.

### `fact_extractor_prompt.md`

Defines the JSON schema for LLM fact extraction.  
Strict rules: no diagnoses, no sensitive inference, no one-off statements.

### `medical_analysis_prompts.md`

Collection of system prompts for various query intents:

| Prompt Name | Route Intent | Use Case |
|-------------|-------------|----------|
| General Medical Summary | `general_rag` | Patient overview |
| Lab Analysis | `lab` | Lab result analysis |
| Medication Review | `medication` | Medication history |
| Imaging Summary | `imaging` | Imaging findings |
| Patient Overview | `overview` | Comprehensive overview |
| Medical Trend Analysis | `timeline` | Trend analysis over time |

### Prompt Selection Flow

```
RoutePlan.prompt_name → PromptSelector component → system prompt text → AnswerSynthesizer
```

---

## 12. Configuration & Environment

All configuration comes from environment variables (see `.env.example`).

### Service Endpoints

| Variable | Default | Purpose |
|----------|---------|---------|
| `POSTGRES_DSN` | `postgresql://app:app@postgres:5432/graph_rag` | PostgreSQL connection |
| `QDRANT_URL` | `http://qdrant:6333` | Qdrant HTTP API |
| `QDRANT_COLLECTION` | `clinical_chunks` | Qdrant collection name |
| `NEO4J_URI` | `bolt://neo4j:7687` | Neo4j bolt protocol |
| `NEO4J_USER` | `neo4j` | Neo4j username |
| `NEO4J_PASSWORD` | `neo4jpass` | Neo4j password |
| `OPENAI_BASE_URL` | `http://host.docker.internal:20218/v1` | LLM API base URL |
| `EMBEDDING_BASE_URL` | `http://host.docker.internal:20218/v1` | Embedding API base URL |
| `RERANKER_BASE_URL` | `http://host.docker.internal:20218/v1` | Reranker API base URL |
| `LANGFLOW_URL` | `http://langflow:7860` | Langflow API URL |

### Model Configuration

| Variable | Default | Purpose |
|----------|---------|---------|
| `OPENAI_MODEL` | `placeholder-chat-model` | Answer generation model |
| `EMBEDDING_MODEL` | `BAAI/bge-m3` | Embedding model |
| `RERANKER_MODEL` | `placeholder-reranker-or-llm` | Reranker model |
| `FACT_EXTRACTOR_MODEL` | `placeholder-small-llm` | Fact extraction model |
| `ROUTER_MODEL` | `placeholder-small-llm` | Router enrichment model |
| `HYDE_MODEL` | `placeholder-small-llm` | HyDE generation model |

### Feature Flags

| Variable | Default | Purpose |
|----------|---------|---------|
| `LANGFLOW_USE_FLOW_FOR_CHAT` | `false` | Delegate chat to Langflow flow |
| `LANGFLOW_USE_FLOW_FOR_INGEST` | `false` | Delegate ingestion to Langflow flow |
| `HYBRID_SEARCH_ENABLED` | `false` | Enable sparse+dense hybrid search |
| `ENABLE_STARTUP_INGEST` | `false` | Auto-ingest on API startup |

### Langflow Flow IDs

| Variable | Purpose |
|----------|---------|
| `LANGFLOW_CHAT_FLOW_ID` | Flow to use when `LANGFLOW_USE_FLOW_FOR_CHAT=true` |
| `LANGFLOW_INGEST_FLOW_ID` | Flow to use when `LANGFLOW_USE_FLOW_FOR_INGEST=true` |

### Paths & Tenant

| Variable | Default | Purpose |
|----------|---------|---------|
| `EXAMINATIONS_DIR` | `/app/examinations` | Directory for batch ingestion |
| `TENANT_ID` | `default` | Multi-tenant partition |

---

## Appendix: Quick Reference

### File Inventory

```
E:\Workspace\healthcare_graphRAG_platform/
├── docs/
│   └── ARCHITECTURE.md              ← This file
├── schemas/
│   ├── postgres_schema.sql           # PostgreSQL DDL (10 tables)
│   ├── neo4j_constraints.cypher      # 16 constraints + 3 indexes
│   ├── qdrant_collection_schema.json # 10 payload fields + hybrid config
│   ├── chunk_contracts.yaml          # 9 chunk types with rules
│   └── clinical_json_schema.json     # Expected JSON structure
├── src/clinical_rag/
│   ├── __init__.py
│   ├── api.py                        # FastAPI app (11 endpoint routes)
│   ├── config.py                     # Settings dataclass (28 params)
│   ├── models.py                     # 14 domain dataclasses
│   ├── clients.py                    # 5 external service clients
│   ├── parser.py                     # JSON parser (1 public function)
│   ├── normalizer.py                 # Entity normalizer (6 functions)
│   ├── abnormal.py                   # Lab abnormal detector
│   ├── chunks.py                     # Chunk builder (9 chunk types)
│   ├── qdrant_payload.py             # Payload builder + point ID
│   ├── neo4j_mapper.py               # Graph projection builder
│   ├── postgres_repo.py              # PostgreSQL repository (13 methods)
│   ├── ingestion.py                  # Ingestion orchestrator
│   ├── ingest_directory.py           # CLI batch ingestion
│   ├── init_system.py                # System initialization
│   ├── router.py                     # Deterministic query router
│   ├── retrieval.py                  # In-memory chunk store
│   ├── query_pipeline.py             # Query orchestrator
│   ├── prompting.py                  # Answer synthesis
│   ├── facts.py                      # Fact extraction
│   └── langflow_contracts.py         # Contract YAML loader
├── langflow/custom_components/
│   ├── __init__.py                   # Re-exports 21 components
│   ├── base.py                       # ThinComponent base class
│   ├── ingestion/ (7 components)
│   ├── query/ (3 components)
│   ├── generation/ (2 components)
│   ├── memory/ (3 components)
│   └── rerank/ (1 component)
├── prompts/
│   ├── router_schema_prompt.md
│   ├── fact_extractor_prompt.md
│   └── medical_analysis_prompts.md
├── tests/
│   └── TEST_SPEC.md
├── docker-compose.yml
└── .env.example
```

### Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| PostgreSQL as source of truth | Can rebuild Neo4j and Qdrant from scratch; full audit trail |
| Minimal Qdrant payload | Reduces storage cost; prevents using Qdrant as clinical source of truth |
| Schema-aware chunks | Preserves clinical semantics; enables chunk-type filtering |
| Hash-based ref codes | Deterministic, idempotent, debuggable |
| No mock data in tests | Real clinical JSON fixtures only |
| Thin Langflow wrappers | Business logic is testable outside Langflow container |
| 4-section answer format | Separates evidence from memory from interpretation |
| Deterministic + LLM routing | Deterministic for reliability, LLM for edge cases |
| HyDE only for broad queries | Prevents hallucinated values in exact queries |
