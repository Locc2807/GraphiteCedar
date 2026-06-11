# Project Specification: Clinical Graph RAG

## 1. Objective

Build a clinical RAG system that ingests structured JSON medical examination files and supports patient-specific question answering.

The system must ingest structured clinical data into:

1. PostgreSQL as source of truth.
2. Neo4j as graph projection for timelines, relationships, facts, and structured clinical queries.
3. Qdrant collection `clinical_chunks` as hybrid retrieval index with minimal metadata.

The system must support:

- Patient overview queries.
- Latest encounter queries.
- Lab abnormality queries.
- Lab trends over time.
- Imaging report queries.
- Medication and prescription queries.
- Condition timeline queries.
- Personalized advice using dynamic patient memory stored as Neo4j `FactNode` and PostgreSQL `patient_facts`.

## 2. Non-goals

Do not build a diagnostic medical decision system.
Do not replace clinician judgment.
Do not store all JSON fields as Qdrant payload.
Do not flatten JSON into arbitrary text chunks.
Do not create collection-per-patient or collection-per-type in Qdrant.
Do not generate fake/mock clinical data to make tests pass.

## 3. Tech stack

- FastAPI: upload and query gateway.
- PostgreSQL: source-of-truth relational database.
- Neo4j: clinical graph projection.
- Qdrant: vector/hybrid retrieval index.
- Langflow: orchestration and custom components.
- OpenAI-compatible LLM endpoint: configurable placeholder.
- OpenAI-compatible embedding endpoint: configurable placeholder.
- Embedding model: `BAAI/bge-m3` or equivalent BGE-M3 service.
- Docker Compose: local development runtime.

## 4. Data source model

Each input JSON file is expected to be an array of examination objects. Each examination usually contains:

- patient identity reference: `patient_ref_code`
- encounter reference: `examination_ref_code`
- date: `date_of_examination`
- diagnosis/narrative fields: `pathological`, `medical_history`, `diagnose`, `summary`, `note`
- vitals: `blood_pressure`, `heart_rate`, `temperature`, `breathing_rate`, `weight`, `height`, `bmi`
- imaging reports: `image_analyse[]`
- lab panels: `test[]` and nested `test_items[]`
- prescriptions: `drugs[]` and nested `drug_items[]`

The parser must tolerate missing optional fields, empty strings, nulls, malformed blood pressure such as `/`, and unknown extra fields.

## 5. Source-of-truth rule

PostgreSQL must be sufficient to rebuild Qdrant and Neo4j from scratch.

Therefore:

- raw uploaded JSON must be stored in PostgreSQL or an object store referenced by PostgreSQL.
- all normalized entities must be written to PostgreSQL before graph/vector upserts are considered successful.
- Qdrant points must point back to PostgreSQL via `chunk_ref_code`.
- Neo4j nodes must point back to PostgreSQL via ref_code fields.

## 6. Qdrant design

Collection name: `clinical_chunks`.

Qdrant stores:

- dense vector
- sparse vector if available
- minimal payload needed for filtering and PostgreSQL lookup

Qdrant must not store full clinical text unless explicitly enabled for debugging. Full chunk text lives in PostgreSQL `clinical_chunks`.

Required Qdrant payload fields:

```json
{
  "tenant_id": "default",
  "patient_ref_code": "DR...",
  "chunk_ref_code": "CHK_...",
  "chunk_type": "lab_panel",
  "date": "2026-01-20",
  "source_ref_type": "test",
  "source_ref_code": "XNSH_XN...",
  "parent_ref_code": "HSKBNT...",
  "examination_ref_code": "HSKBNT...",
  "is_abnormal": false
}
```

## 7. Chunk types

Initial chunk types:

1. `encounter_overview`
2. `clinical_note`
3. `lab_panel`
4. `lab_item_abnormal`
5. `imaging_report`
6. `prescription`
7. `drug_item`
8. `condition_timeline`
9. `memory_fact` optional

Use `chunk_contracts.yaml` as the exact source of truth.

## 8. Neo4j design

Neo4j stores graph relationships and dynamic memory.

Core node labels:

- `Patient`
- `Encounter`
- `Doctor`
- `Facility`
- `VitalObservation`
- `DiagnosisMention`
- `ConditionConcept`
- `LabPanel`
- `LabObservation`
- `LabTestConcept`
- `ImagingStudy`
- `ImagingFinding`
- `BodyStructure`
- `Prescription`
- `MedicationOrder`
- `DrugConcept`
- `FactNode`

Core relation examples:

```cypher
(:Patient)-[:HAS_ENCOUNTER]->(:Encounter)
(:Encounter)-[:HAS_LAB_PANEL]->(:LabPanel)
(:LabPanel)-[:HAS_OBSERVATION]->(:LabObservation)
(:LabObservation)-[:OF_TEST]->(:LabTestConcept)
(:Encounter)-[:HAS_IMAGING]->(:ImagingStudy)
(:ImagingStudy)-[:HAS_FINDING]->(:ImagingFinding)
(:Encounter)-[:HAS_PRESCRIPTION]->(:Prescription)
(:Prescription)-[:CONTAINS]->(:MedicationOrder)
(:MedicationOrder)-[:OF_DRUG]->(:DrugConcept)
(:Patient)-[:HAS_FACT]->(:FactNode)
```

## 9. Dynamic personalization memory

Memory is not clinical evidence. It is personalization context.

`FactNode` stores patient-specific facts extracted from chat, such as:

- preferences
- adherence hints
- lifestyle constraints
- communication style preference
- patient goals
- care-plan constraints explicitly stated by the user/patient

Do not store speculative clinical judgments as memory facts.

All facts must have:

- source message ref
- confidence
- status
- extracted_at
- last_seen_at
- fact_type

## 10. Query routing

The router must output structured JSON, not free-form text.

Required router output:

```json
{
  "intent": "overview | lab | imaging | medication | timeline | abnormal | graph_fact | memory_personalized | general_rag",
  "patient_ref_code": "DR...",
  "time_scope": "latest | all | date_range | specific_date | unspecified",
  "entities": ["HbA1c"],
  "use_neo4j": true,
  "use_qdrant": true,
  "use_hyde": false,
  "chunk_types": ["lab_panel"],
  "prompt_name": "abnormal_lab_prompt"
}
```

Routing defaults:

- Exact numeric/trend/date queries: Neo4j/PostgreSQL first.
- Narrative report queries: Qdrant hybrid first, then PostgreSQL fetch.
- Patient summary: Neo4j timeline + Qdrant overview chunks.
- Personalization: FactNode retrieval + clinical evidence retrieval.
- HyDE only for broad semantic/narrative queries, never for exact ref_code/lab value/date/drug queries.

## 11. Reranking

Reranker input must be full text fetched from PostgreSQL by `chunk_ref_code`, not text stored in Qdrant.

Reranker output must preserve original chunk refs and scores.

## 12. Safety rule

Generated answer must distinguish:

- clinical evidence
- structured measurements
- personalization memory
- model interpretation

The answer must not claim unsupported diagnoses or treatment changes.
