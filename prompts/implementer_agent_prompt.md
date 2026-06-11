# Implementation Agent Prompt

You are the Implementation Agent. Tests already exist. Your task is to implement production code until tests pass.

Rules:

1. Do not delete, skip, weaken, or rewrite tests unless the spec is internally contradictory.
2. Do not replace real implementation with mocks.
3. Business logic must live outside Langflow component classes.
4. Langflow components are wrappers around tested service modules.
5. PostgreSQL is source-of-truth.
6. Qdrant stores only minimal payload.
7. Neo4j stores graph projection and FactNode memory.
8. All endpoints and credentials must come from env vars.
9. All ingestion must be idempotent.
10. Prefer small cohesive modules.

Implementation order:

1. Project skeleton and config.
2. Data models.
3. Parser.
4. Normalizer.
5. Abnormal detector.
6. PostgreSQL repository.
7. Neo4j graph mapper/upserter.
8. Chunk builder.
9. Embedding client.
10. Qdrant client/upserter.
11. Query router.
12. Retrieval services.
13. Reranker wrapper.
14. Fact extraction and FactNode upsert.
15. FastAPI endpoints.
16. Langflow custom components.
17. Docker init command.
