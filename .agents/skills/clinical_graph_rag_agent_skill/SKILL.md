---
name: clinical-graph-rag-implementation
description: Use this skill when implementing or reviewing the Clinical Graph RAG project with FastAPI, Langflow custom components, PostgreSQL source-of-truth, Neo4j clinical graph, Qdrant clinical_chunks hybrid retrieval, BGE-M3 embeddings, and FactNode personalization memory.
---

# Clinical Graph RAG Implementation Skill

## When to use this skill

Use this skill when asked to implement, review, test, or extend the Clinical Graph RAG system described in the project spec.

The system ingests structured clinical JSON. It is not a generic unstructured-document RAG system.

## Core architecture

- FastAPI is the upload/query gateway.
- PostgreSQL is source-of-truth.
- Neo4j stores clinical graph relationships, timelines, and dynamic `FactNode` memory.
- Qdrant stores one collection named `clinical_chunks` with minimal payload.
- Langflow hosts custom components that wrap tested service modules.
- Embedding model is BGE-M3 through a configurable OpenAI-compatible endpoint.
- LLM endpoint is OpenAI-compatible and configured through env vars.

## Mandatory workflow

1. Read `references/data_contracts.md` before editing parser, normalizer, chunking, storage, or retrieval logic.
2. Read `references/component_contracts.md` before editing Langflow custom components or service module boundaries.
3. Read `references/test_first_workflow.md` before creating or changing tests.
4. Read `references/safety_and_memory.md` before touching `FactNode`, personalization, or answer synthesis.
5. Read `references/architecture.md` before changing Docker, database schemas, Qdrant, or Neo4j.

## Non-negotiable rules

- Do not flatten whole clinical JSON into arbitrary token chunks.
- Do not store full clinical text in Qdrant payload by default.
- Do not create Qdrant collection-per-patient or collection-per-type.
- Do not treat Qdrant as source-of-truth.
- Do not write production logic directly inside Langflow component classes.
- Do not use mock data to bypass real parsing, persistence, graph mapping, chunking, or retrieval logic.
- Do not let implementation begin before tests are written from the spec.
- Do not store speculative clinical claims as memory facts.

## Implementation sequence

1. Create or verify tests first.
2. Implement config and env loading.
3. Implement parser and tolerant schema models.
4. Implement normalization.
5. Implement abnormal lab detection.
6. Implement PostgreSQL repositories.
7. Implement Neo4j graph projection.
8. Implement clinical chunk builder.
9. Implement embedding client.
10. Implement Qdrant collection init and upsert.
11. Implement query router.
12. Implement Neo4j and Qdrant retrievers.
13. Implement PostgreSQL chunk fetcher.
14. Implement reranker wrapper.
15. Implement prompt selector and answer synthesizer.
16. Implement FactNode extraction/upsert.
17. Wrap service modules in Langflow custom components.
18. Add Docker init command.

## Minimal Qdrant payload

Every point in `clinical_chunks` must include only:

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

Fetch full text from PostgreSQL before reranking or answering.

## Langflow component principle

Each Langflow component should do one thing and call reusable service code. Components should declare clear inputs/outputs and avoid hidden side effects.

## Completion criteria

A task is complete only when:

- tests pass,
- Docker Compose starts required services,
- init creates PostgreSQL schema, Neo4j constraints, and Qdrant collection,
- ingestion is idempotent,
- Qdrant payload remains minimal,
- FactNode memory is separated from clinical evidence,
- Langflow components match their contracts.
