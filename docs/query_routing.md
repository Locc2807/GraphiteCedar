# Query Routing

## Goal

Route each user question to the cheapest reliable retrieval path.

## Route plan schema

See `schemas/api_openapi_contract.yaml` and `langflow/component_io_contracts.yaml`.

## Routing rules

- Use Neo4j for trend, latest numeric values, medication history, encounter timeline, FactNode memory.
- Use Qdrant for semantic/narrative evidence retrieval.
- Use PostgreSQL to fetch complete chunk text by `chunk_ref_code`.
- Use HyDE only for broad semantic queries.
- Do not use HyDE for exact lab names, dates, ref codes, or drug names.
- Always filter Qdrant by `patient_ref_code` when patient context is known.

## Example

Question:

```text
HbA1c của bệnh nhân này qua thời gian thế nào?
```

Route:

```json
{
  "intent": "lab",
  "use_neo4j": true,
  "use_qdrant": false,
  "use_hyde": false,
  "entities": ["HbA1c"],
  "chunk_types": []
}
```

Question:

```text
Tóm tắt tình trạng bệnh gan của bệnh nhân này và điểm cần lưu ý.
```

Route:

```json
{
  "intent": "timeline",
  "use_neo4j": true,
  "use_qdrant": true,
  "use_hyde": true,
  "entities": ["liver", "hepatitis", "fibroscan"],
  "chunk_types": ["encounter_overview", "lab_panel", "imaging_report", "condition_timeline"]
}
```
