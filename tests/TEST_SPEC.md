# Test Specification

Tests must be created before production code.

## Unit tests

### Parser

Must test:

- JSON root array.
- JSON root single object accepted if implementation chooses to support it.
- Missing optional fields.
- Unknown extra fields preserved.
- Missing `patient_ref_code` fails.
- Missing `examination_ref_code` fails.

### Normalizer

Must test:

- empty string -> null for optional fields.
- blood pressure `130/82` -> systolic 130, diastolic 82.
- blood pressure `/` -> raw preserved, systolic/diastolic null.
- numeric result `5.8` -> 5.8.
- percent result `62%` -> 62.0.
- scientific result `8.2 x 10² copies/ml` parsed if supported, otherwise raw preserved and numeric null.
- quantity `30.0` -> 30.0.

### Abnormal detector

Must test:

- `62%` with `> 80%` -> abnormal low.
- `0.65` with `> 0.70` -> abnormal low.
- `7.2` with `3.9 - 6.4` -> abnormal high.
- `285` with `120 - 420` -> normal.
- `ÂM TÍNH` with `ÂM TÍNH` -> normal.
- `DƯƠNG TÍNH` with `ÂM TÍNH` -> abnormal qualitative.
- empty normal range -> abnormal unknown/null, not false confidence.

### Chunk builder

Must test exact chunk outputs for:

- encounter_overview
- lab_panel
- lab_item_abnormal
- imaging_report
- prescription
- drug_item

Each chunk must have:

- stable chunk_ref_code
- required metadata
- text_for_embedding
- text_for_llm
- content hash

### Qdrant payload builder

Must test payload contains only allowed minimal fields.
Must fail if full clinical text leaks into Qdrant payload.

### Neo4j graph mapper

Must test generated Cypher parameters or graph DTOs for:

- Patient -> Encounter
- Encounter -> LabPanel -> LabObservation -> LabTestConcept
- Encounter -> ImagingStudy
- Encounter -> Prescription -> MedicationOrder -> DrugConcept
- Patient -> FactNode

## Integration tests

Use Docker Compose test profile.

Must test:

1. Upload fixture JSON.
2. Raw file stored in PostgreSQL.
3. Normalized records stored.
4. Neo4j nodes and relationships exist.
5. Qdrant collection contains points with minimal payload.
6. Query latest labs returns structured result from Neo4j/PostgreSQL.
7. Query semantic imaging summary returns Qdrant candidate then PostgreSQL chunk text.
8. Fact extraction writes PostgreSQL patient_facts and Neo4j FactNode.

## Contract tests for Langflow components

Each custom component must be importable as Python.
Each component must expose expected inputs/outputs.
Business logic must be testable outside Langflow.

## Forbidden test pattern

Do not assert only that a function was called.
Assert actual parsed values, actual chunk metadata, actual graph DTOs, and actual database rows.
