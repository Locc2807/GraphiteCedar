# Clinical Graph RAG Project Spec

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
