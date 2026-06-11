# Langflow Components Reference

Langflow custom components should be Python classes with clear inputs and outputs.

Recommended file layout:

```text
langflow/custom_components/clinical_rag/
  __init__.py
  ingestion_parser.py
  normalizer.py
  abnormal_detector.py
  chunk_builder.py
  embedder.py
  qdrant_upserter.py
  neo4j_retriever.py
  qdrant_retriever.py
  reranker.py
  prompt_selector.py
  fact_memory.py
```

Each component imports service code from `src/clinical_rag`.

Bad:

```text
component contains all ingestion logic
```

Good:

```text
component validates Langflow input, calls service, returns typed output
```

Component category should be stable, for example:

```text
Clinical RAG / Ingestion
Clinical RAG / Query
Clinical RAG / Memory
```
