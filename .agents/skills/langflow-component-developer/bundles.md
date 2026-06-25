# Langflow Custom Components — Inventory

> Generated: 2026-06-24
> Purpose: Check **before creating any new component**.
> Format: Domain > Component > Class/File/IO/Logic/Notes.

---

## 1. Domain: `clinical_ingest` — Ingestion Pipeline

Path: `langflow/custom_components/clinical_ingest/`

3-branch parallel pipeline: Read File → Parser → (ChunkBuilder→Qdrant | Neo4jGraphBuilder | DocWriter→PG). Embedder and Upserter replaced by built-in `OpenAIEmbeddings` + `QdrantVectorStoreComponent`.

### 1.0 ClinicalDataParser
| Field | Value |
|---|---|
| Class | `ClinicalDataParser` |
| File | `clinical_ingest/data_parser.py` |
| display_name | "Clinical Data Parser" |
| description | Parse clinical JSON, normalize to `NormalizedClinicalBundle` |
| icon | file-text |
| Pattern | Thin wrapper (~95 lines) |

- **Inputs**:
  - `file_data` (DataInput[Message,Data], required): Raw clinical JSON from built-in Read File
  - `filename` (StrInput, optional): Original filename
- **Outputs**: `parsed_bundle` (`parse` → Data)
- **Logic**:
  1. Unwrap file_data from Data/Message/bytes/dict
  2. `parsing.parser.parse_clinical_json(file_bytes, filename)` → `ParsedClinicalFile`
  3. `parsing.normalizer.normalize_bundle(parsed)` → `NormalizedClinicalBundle`
  4. Compute SHA-256 hash; `file_ref_code = "FILE:{sha[:16]}"`; extract `patient_ref_code`
  5. Return `Data({"normalized_bundle", "raw_json", "file_ref_code", "patient_ref_code", "filename", "content_sha256"})`
- **Notes**:
  - Consumes built-in Read File output (Message/Data).
  - No persistence; downstream `ClinicalDocumentWriter` handles PG persist.
  - Errors return Data with error flag.

### 1.1 ClinicalDocumentWriter
| Field | Value |
|---|---|
| Class | `ClinicalDocumentWriter` |
| File | `clinical_ingest/document_writer.py` |
| Pattern | Thin wrapper (~60 lines) |

- **Inputs**:
  - `parsed_data` (DataInput, required): Output from `ClinicalDataParser`
- **Outputs**: `persist_result` (`write` → Data)
- **Logic**:
  1. Unwrap Data, extract bundle + ref codes + raw JSON + sha256
  2. `PostgresRepository(settings.postgres_dsn)`
  3. `repo.save_raw_file(file_ref_code)` then `repo.upsert_normalized_bundle(bundle, file_ref_code)`
  4. Return `Data({"persisted", "file_ref_code", "patient_ref_code"})`
- **Notes**:
  - Built-in SQL component is SELECT-only (no INSERT); custom adapter required.
  - PG failure → `Data({"persisted": False})` with warning.

### 1.2 ClinicalChunkBuilder
| Field | Value |
|---|---|
| Class | `ClinicalChunkBuilder` |
| File | `clinical_ingest/chunk_builder.py` |
| Pattern | Thin wrapper (~48 lines) |

- **Inputs**:
  - `normalized_bundle` (DataInput, required): Bundle from `ClinicalDocumentWriter`
- **Outputs**: `chunks` (`build_chunks` → Data)
- **Logic**: `ingestion.chunks.build_chunks(bundle)` → `list[ClinicalChunk]`; return `Data({"chunks": ...})`
- **Notes**:
  - Chunk types: `encounter_overview`, `clinical_note`, `lab_panel`, `lab_item`, `imaging_report`, `prescription`, `drug_item`.
  - Deterministic `ref_code: CHK:{patient}:{chunk_type}:{source_ref}:{sha[:12]}`.
  - ALL lab items embedded (not only abnormal).

### 1.3 ClinicalEmbedder
| Field | Value |
|---|---|
| Class | `ClinicalEmbedder` |
| File | `clinical_ingest/embedder.py` |
| Pattern | Thin wrapper (~64 lines) |

- **Inputs**:
  - `chunks` (DataInput, required): Chunks from `ClinicalChunkBuilder`
- **Outputs**: `embedded_chunks` (`embed` → Data)
- **Logic**: `EmbeddingClient(settings)`; `client.embed_texts([c.text_for_embedding for c in chunks])` → `Data({"chunks", "embeddings"})`
- **Notes**:
  - Service: `config.clients.EmbeddingClient` (openai SDK), uses BGE-m3 via NVIDIA/vLLM endpoint.
  - On failure: empty embeddings with error key.

### 1.4 QdrantUpserter
| Field | Value |
|---|---|
| Class | `QdrantUpserter` |
| File | `clinical_ingest/qdrant_upserter.py` |
| Pattern | Thin wrapper (~77 lines) |

- **Inputs**:
  - `embedded_chunks` (DataInput, required): Chunks + embeddings from `ClinicalEmbedder`
- **Outputs**: `upsert_result` (`upsert` → Data)
- **Logic**:
  1. Validate `len(chunks) == len(embeddings)`
  2. `QdrantClient(settings.qdrant_url, settings.qdrant_collection)`
  3. `client.ensure_collection(vector_size)` — creates collection with dense (cosine) + sparse vectors
  4. `client.upsert_chunks(chunks, embeddings)` with deterministic UUID5 IDs
  5. Return `Data({"upserted": count, "collection": name})`
- **Notes**:
  - Collection: `clinical_chunks` (configurable via `QDRANT_COLLECTION`).
  - Payload indexes: `tenant_id`, `patient_ref_code`, `examination_ref_code`, `chunk_ref_code`, `chunk_type`, `source_ref_type`, `source_ref_code`, `date`, `is_abnormal`.
  - Point ID via `config.qdrant_payload.make_qdrant_point_id`.

### 1.5 Neo4jGraphBuilder
| Field | Value |
|---|---|
| Class | `Neo4jGraphBuilder` |
| File | `clinical_ingest/neo4j_graph_builder.py` |
| Pattern | Thin wrapper (~78 lines) |

- **Inputs**:
  - `normalized_bundle` (DataInput, required): Bundle from `ClinicalDocumentWriter`
- **Outputs**: `graph_result` (`build_graph` → Data)
- **Logic**:
  1. Unwrap bundle
  2. `ingestion.neo4j_mapper.build_graph_projection(bundle)` → `GraphProjection`
  3. `Neo4jClient(settings)`; `client.upsert_patient_graph(graph.nodes, graph.relationships)`
  4. `client.close()` in finally
  5. Return `Data({"nodes": n, "relationships": r, "patient_ref_code"})`
- **Notes**:
  - Labels: `Patient`, `Examination`, `ImagingReport`, `LabPanel`, `LabResult`, `Prescription`, `Medication`.
  - Relationships: `HAS_EXAMINATION`, `HAS_IMAGING_REPORT`, `HAS_LAB_PANEL`, `HAS_RESULT`, `HAS_PRESCRIPTION`, `HAS_MEDICATION`, `NEXT_EXAMINATION`.
  - `NEXT_EXAMINATION` computed by sorting exams by date per patient.
  - Uses `MERGE` for idempotent upserts.

---

## 2. Domain: `query` — Retrieval Pipeline

Path: `langflow/custom_components/query/`

Pipeline: Query → Analyze → Enrich → Retrieve → Rerank → Fuse → Build Prompt → Validate → Memory.

### 2.1 ClinicalQueryAnalyzer
| Field | Value |
|---|---|
| Class | `ClinicalQueryAnalyzer` |
| File | `query/query_analyzer.py` |
| Pattern | Thin wrapper (~75 lines) |

- **Inputs**:
  - `query` (HandleInput[Message], required): User chat message
  - `patient_ref_code` (StrInput, optional)
- **Outputs**: `analysis` (`analyze` → Data)
- **Logic**: Extract query text; `LLMClient` + `QueryAnalyzer(llm)`; `analyzer.analyze(query_text, patient_ref)` → `QueryAnalysis` (Pydantic); flatten fields to Data.
- **Notes**:
  - Service: `retrieval.query_analyzer.QueryAnalyzer`.
  - Structured output via `complete_structured(QueryAnalysis)`.
  - Fast-path: trivial queries (pure patient ref, short ASCII no clinical keywords).
  - Fallback: keyword-based intent detection when LLM unavailable.
  - Intent types: `general`, `lab_review`, `medication`, `diagnosis`, `timeline`.

### 2.2 HyDEGateComponent
| Field | Value |
|---|---|
| Class | `HyDEGateComponent` |
| File | `query/hyde_gate.py` |
| Pattern | Conditional gate (~94 lines) |

- **Inputs**:
  - `analysis` (HandleInput[Data, JSON], required): From `ClinicalQueryAnalyzer`
- **Outputs**: `enriched_analysis` (`gate` → Data)
- **Logic**: If `need_hyde=True` AND `hyde_document` blank: `LLMClient.complete_text` with hardcoded Vietnamese HyDE prompt to generate 3-5 sentence hypothetical doc; inject into analysis payload. Else pass-through.
- **Notes**: Gap-filler only triggers after SLM marks `need_hyde=True`.

### 2.3 VectorRetrieverComponent
| Field | Value |
|---|---|
| Class | `VectorRetrieverComponent` |
| File | `query/vector_retriever.py` |
| Pattern | Thin wrapper (~87 lines) |

- **Inputs**:
  - `analysis` (HandleInput[Data, JSON], required): From analyzer
  - `patient_ref_code` (StrInput, optional)
- **Outputs**: `candidates` (`retrieve` → Data)
- **Logic**: Normalize analysis; reconstruct `QueryAnalysis` with `vector=True` (SLM plan advisory); instantiate `EmbeddingClient` + `QdrantClient` + `VectorRetriever`; `retriever.retrieve(analysis, patient_ref)` → `list[RetrievalCandidate]`; return Data with candidates, source, query_intent, count.
- **Notes**:
  - Service: `retrieval.vector_retriever.VectorRetriever`.
  - Search text priority: HyDE doc → rewritten query → SLM `vector_query` → user intent.
  - Filters by `patient_ref_code` if provided.
  - `source="vector"`.

### 2.4 SQLRetrieverComponent
| Field | Value |
|---|---|
| Class | `SQLRetrieverComponent` |
| File | `query/sql_retriever.py` |
| Pattern | Thin wrapper (~78 lines) |

- **Inputs**:
  - `analysis` (HandleInput[Data, JSON], required)
  - `patient_ref_code` (StrInput, optional)
- **Outputs**: `candidates` (`retrieve` → Data)
- **Logic**: Normalize; reconstruct `QueryAnalysis` with `sql=True`; `SQLRetriever(postgres_dsn)`; `retriever.retrieve(...)`; `source="sql"`.
- **Notes**:
  - Service: `retrieval.sql_retriever.SQLRetriever`.
  - Safety: SLM-generated SQL must be SELECT-only.
  - Validation: `_is_safe_select` — starts with SELECT, no semicolons, no DDL/DML tokens.
  - Allowed tables: `examinations`, `lab_items`, `lab_panels`, `prescriptions`, `drug_items`, `image_reports`, `clinical_chunks`.

### 2.5 GraphRetrieverComponent
| Field | Value |
|---|---|
| Class | `GraphRetrieverComponent` |
| File | `query/graph_retriever.py` |
| Pattern | Thin wrapper (~79 lines) |

- **Inputs**:
  - `analysis` (HandleInput[Data, JSON], required)
  - `patient_ref_code` (StrInput, optional)
- **Outputs**: `evidence` (`retrieve` → Data)
- **Logic**: Reconstruct `QueryAnalysis` with `graph=True`; `Neo4jClient` + `GraphRetriever(neo4j)`; `retriever.retrieve(...)` → `list[GraphEvidence]`; return Data with evidence, source, query_intent, evidence_count.
- **Notes**:
  - Service: `retrieval.graph_tools.GraphRetriever`.
  - Predefined Cypher patterns only (no free-form Cypher); patterns: `lab_review`, `medication`, `diagnosis`, `timeline`, `general`.
  - `patient_ref_code` required for graph retrieval.
  - Parameters use Cypher `$placeholders` (never string interpolation).

### 2.6 ClinicalRerankerComponent
| Field | Value |
|---|---|
| Class | `ClinicalRerankerComponent` |
| File | `query/reranker.py` |
| Pattern | Thin wrapper (~80 lines) |

- **Inputs**:
  - `query` (HandleInput[Message], required): Original user query
  - `candidates` (HandleInput[Data, JSON], required): From retrievers
- **Outputs**: `ranked_candidates` (`rerank` → Data)
- **Logic**: Normalize (dedup by `chunk_ref_code`); build `RetrievalCandidate` list; `Reranker(settings.reranker_*)`; `reranker.rerank(query_text, candidates, top_k=5)`; return Data with ranked candidates, counts, query_text.
- **Notes**:
  - Service: `retrieval.reranker.Reranker` (NVIDIA API via httpx).
  - Fallback: truncate original list if reranker fails.
  - `top_k=5` hardcoded.
  - WARNING logging of runtime data shapes.

### 2.7 ContextFusionComponent
| Field | Value |
|---|---|
| Class | `ContextFusionComponent` |
| File | `query/context_fusion.py` |
| Pattern | Thin wrapper (~89 lines) |

- **Inputs**:
  - `ranked_candidates` (HandleInput[Data, JSON], required): From reranker
  - `graph_evidence` (HandleInput[Data, JSON], optional): From graph retriever
  - `memory_entries` (HandleInput[Data, JSON], optional): Active memories
- **Outputs**: `fused_context` (`fuse` → Data)
- **Logic**: Normalize three inputs (dedup candidates); construct typed objects; `retrieval.context_fusion.fuse_context(candidates, [], evidence, memory)`; return fused dict + input counts.
- **Notes**:
  - Dedup priority: vector (scored) → SQL → graph (default 0.5).
  - Sorted by score desc, `top_k=10`.
  - Produces: `clinical_context`, `structured_data`, `memory_context`, `all_candidates`.

### 2.8 PromptBuilderComponent (Selector)
| Field | Value |
|---|---|
| Class | `PromptBuilderComponent` |
| File | `query/prompt_builder.py` |
| Pattern | Pure selector (~74 lines) |

- **Inputs**:
  - `analysis` (HandleInput[Data, JSON], required): QueryAnalysis from ClinicalQueryAnalyzer
  - `fused_context` (HandleInput[Data, JSON], required): From ContextFusionComponent
- **Outputs**:
  - `template_text` (`build_template` → Message): Vietnamese system prompt selected by `intent_classification`
  - `user_context` (`build_user_context_output` → Message): Assembled user context from clinical/structured/memory data
- **Logic**:
  1. Normalize `analysis` → `QueryAnalysis` Pydantic; normalize `fused_context` → dict
  2. `select_intent_template(analysis)` → picks PROMPTS[analysis.intent_classification] (fallback: `general`)
  3. `build_user_context(context, user_intent, patient_scope)` → assembles sections with clinical evidence, structured data, memory
  4. Returns each as `Message(text=...)`
- **Notes**:
  - Pure selector — NO LLM calls. Template substitution handled downstream by built-in `PromptTemplate` component.
  - 5 hardcoded Vietnamese prompts: `general`, `lab_review`, `medication`, `diagnosis`, `timeline`.
  - Prompts instruct model to rephrase, not copy raw chunks.
  - Service helper: `src/retrieval/prompt_builder.py` (also used by `QueryPipeline` service).

### 2.9 SafetyValidatorComponent
| Field | Value |
|---|---|
| Class | `SafetyValidatorComponent` |
| File | `query/safety_validator.py` |
| Pattern | Thin wrapper (~69 lines) |

- **Inputs**:
  - `query` (HandleInput[Message], required)
  - `answer` (HandleInput[Message], required): From Agent
  - `context` (HandleInput[Data, JSON], optional)
- **Outputs**: `validated_answer` (`validate` → Message)
- **Logic**: Normalize query/answer/context; `LLMClient` + `SafetyValidator(llm)`; `validator.validate(...)`; if unsafe with `revised_answer`, return revised; else original.
- **Notes**:
  - Service: `retrieval.safety_validator.SafetyValidator`.
  - Checks: hallucination, dangerous medical advice, missing disclaimer.
  - Fail-open: returns original if validator down.
  - Returns `Message(text=...)` directly (not Data-wrapped).

### 2.10 MemoryManagerComponent
| Field | Value |
|---|---|
| Class | `MemoryManagerComponent` |
| File | `query/memory_manager.py` |
| Pattern | Thin wrapper (~90 lines) |

- **Inputs**:
  - `patient_ref_code` (StrInput, optional)
  - `query` (HandleInput[Message], optional)
  - `answer` (HandleInput[Message], optional)
- **Outputs**: `memory_result` (`manage` → Data)
- **Logic**: If `patient_ref_code`: `manager.get_memory(patient_ref)` for active. If all 3 inputs: `manager.extract_and_store(...)` for new facts. Return Data with `active_memories`, `new_facts`.
- **Notes**:
  - Service: `retrieval.memory_manager.MemoryManager`.
  - Backed by PG tables `memory_profile`, `memory_clinical`.
  - Fact extraction via LLM with JSON mode.
  - Silent failure: empty lists on error.

### 2.11 QueryPipelineComponent
| Field | Value |
|---|---|
| Class | `QueryPipelineComponent` |
| File | `query/query_pipeline.py` |
| Pattern | God-component orchestrator (~84 lines) |

- **Inputs**:
  - `query` (HandleInput[Message], required)
  - `patient_ref_code` (StrInput, optional)
- **Outputs**: `answer` (`run` → Message)
- **Logic**: Extract query text; instantiate ALL clients (Embedding, Qdrant, Neo4j, LLM); `QueryPipeline(pg_dsn, qdrant, embedder, llm, neo4j, reranker_*)`; `pipeline.answer(query_text, patient_ref_code)`; return `Message(text=result["answer"])`.
- **Notes**:
  - Service: `retrieval.query_pipeline.QueryPipeline`.
  - Runs full pipeline internally: Analyzer → SQL/Vector/Graph Retrievers → Reranker → Memory → fuse_context → build_prompt → SafetyValidator.
  - Returns only final answer (loses intermediate evidence).

---

## 3. Domain: `generation` — LLM

### 3.1 VLLMChatModelComponent
| Field | Value |
|---|---|
| Class | `VLLMChatModelComponent` |
| File | `generation/vllm.py` |
| Pattern | Langflow model adapter (~115 lines) |

- **Inputs**:
  - `model_name` (StrInput, default `langflow`): Model identifier
  - `api_base` (StrInput, default `http://host.docker.internal:20128/v1`): OpenAI-compatible URL
  - `api_key` (SecretStrInput, default empty): API key (optional)
  - `temperature` (SliderInput, default `0.1`, range `0..1`)
  - `max_tokens` (IntInput, default `0` (no limit), range `0..128000`)
  - `json_mode` (BoolInput, default `False`): Request JSON response
  - `model_kwargs` (DictInput, default `--`): Additional params
- **Outputs**: `build_model` → `LanguageModel`
- **Logic**: Collect params; `ChatOpenAI(**params)` from `langchain_openai`; if `json_mode=True`, bind `response_format={"type": "json_object"}`; return `LanguageModel`.
- **Notes**:
  - Extends `LCModelComponent` (Langflow model provider plugin).
  - Output feeds Agent via `LanguageModel` port.
  - Default `api_base` targets local model server at `host.docker.internal:20128/v1`.

---

## 4. Supporting Modules

### 4.1 Data Models (`src/config/models.py`)
| Model | Type | Purpose |
|---|---|---|
| `ParsedClinicalFile` | frozen dataclass | Raw JSON → filename, raw_json, examinations |
| `ParsedExam` | frozen dataclass | Single exam record (raw dict) |
| `NormalizedClinicalBundle` | dataclass | Fully normalized bundle with typed fields |
| `NormalizedExam` | dataclass | Exam with parsed vitals |
| `ClinicalChunk` | frozen dataclass | One chunk ready for embedding |
| `QueryAnalysis` | Pydantic BaseModel | SLM structured output |
| `RetrievalPlan` | Pydantic BaseModel | sql/vector/graph boolean flags |
| `RetrievalCandidate` | dataclass | Retrieved chunk with score |
| `GraphEvidence` | dataclass | Graph-originated evidence |
| `MemoryEntry` | dataclass | Patient memory entry |
| `EntityMention` | dataclass | Detected entity |

### 4.2 Infrastructure Clients (`src/config/clients.py`)
| Client | Technology | Key Methods |
|---|---|---|
| `EmbeddingClient` | openai SDK | `embed_texts()`, `detect_dimension()` |
| `LLMClient` | openai SDK | `complete_text()`, `complete_json()`, `complete_structured()` |
| `QdrantClient` | qdrant-client SDK | `ensure_collection()`, `upsert_chunks()`, `search()` |
| `Neo4jClient` | neo4j Python driver | `apply_constraints()`, `upsert_patient_graph()`, `execute_query()` |
| `LangflowClient` | langflow_sdk | Official Langflow API client |

### 4.3 Retrieval Backends (`src/retrieval/`)
| Module | Class/Function | Purpose |
|---|---|---|
| `retrieval.query_analyzer` | `QueryAnalyzer` | SLM query analysis (fast-path + fallback) |
| `retrieval.vector_retriever` | `VectorRetriever` | Qdrant hybrid search |
| `retrieval.sql_retriever` | `SQLRetriever` | Safe SELECT execution |
| `retrieval.graph_tools` | `GraphRetriever` | Predefined Cypher patterns |
| `retrieval.reranker` | `Reranker` | NVIDIA cross-encoder API |
| `retrieval.context_fusion` | `fuse_context` | Merge + dedup + rank |
| `retrieval.prompt_builder` | `select_intent_template`, `build_user_context` | Intent-based Vietnamese prompt selection + user context assembly |
| `retrieval.safety_validator` | `SafetyValidator` | SLM hallucination check |
| `retrieval.memory_manager` | `MemoryManager` | PG memory CRUD |
| `retrieval.query_pipeline` | `QueryPipeline` | End-to-end orchestrator |
| `retrieval.normalize` | `normalize_*` | Payload coercion helpers |

### 4.4 Ingestion Backends (`src/ingestion/`)
| Module | Class/Function | Purpose |
|---|---|---|
| `ingestion.chunks` | `build_chunks` | Build 7 chunk types from bundle |
| `ingestion.neo4j_mapper` | `build_graph_projection` | Bundle → Neo4j nodes + rels |
| `ingestion.postgres_repo` | `PostgresRepository` | All PG CRUD ops |
| `ingestion.entity_detector` | (none) | Entity detection (no Langflow wrapper yet) |

### 4.5 Configuration & Payload (`src/config/`)
| Module | Purpose |
|---|---|
| `config.qdrant_payload` | `make_qdrant_point_id()`, `build_qdrant_payload()` |
| `config.clients` | All infrastructure clients |
| `config.models` | All data models |

---

## 5. Component Interconnection Map

### Ingestion Flow
```
Read File (built-in)
  → ClinicalDataParser
      ├→ ClinicalDocumentWriter → [PG Store]
      ├→ ClinicalChunkBuilder → qdrant_docs → Qdrant (built-in) + OpenAIEmbeddings (built-in) → [Qdrant]
      └→ Neo4jGraphBuilder → [Neo4j]
```

### Retrieval Flow
```
User Query → ClinicalQueryAnalyzer → HyDEGateComponent → VectorRetriever
                                                         → SQLRetriever
                                                         → GraphRetriever
                                            → ClinicalReranker
                                            → ContextFusionComponent
                                            → PromptBuilderComponent (System + User)
                                            → [LLM / Agent]
                                            → SafetyValidatorComponent
                                            → Final Answer

MemoryManagerComponent reads/writes [PG Memory Tables] in parallel
```

### All-in-One Node
```
User Query → QueryPipelineComponent → Final Answer
              (entire pipeline internally)
```

---

## 6. Reuse Guidelines

### Already exists: ingestion
- Parse + normalize (from Read File) → `ClinicalDataParser`
- PG persist (raw + bundle) → `ClinicalDocumentWriter` (custom — built-in SQL is read-only)
- Build chunks + Qdrant docs → `ClinicalChunkBuilder`
- Neo4j graph projection + upsert → `Neo4jGraphBuilder` (custom — no Langflow built-in for Neo4j)
- Embeddings → built-in `OpenAIEmbeddings` (connects to NVIDIA/vLLM OpenAI-compatible endpoint)
- Vector upsert → built-in `QdrantVectorStoreComponent` (collection `clinical_chunks`)

### Already exists: retrieval
- SLM query analysis → `ClinicalQueryAnalyzer`
- HyDE document gen → `HyDEGateComponent`
- Vector search → `VectorRetrieverComponent`
- SQL retrieval → `SQLRetrieverComponent`
- Graph retrieval → `GraphRetrieverComponent`
- Reranking → `ClinicalRerankerComponent`
- Context fusion → `ContextFusionComponent`
- Prompt building → `PromptBuilderComponent`
- Safety validation → `SafetyValidatorComponent`
- Memory management → `MemoryManagerComponent`
- Full pipeline orchestrator → `QueryPipelineComponent`

### Already exists: generation
- OpenAI-compatible LLM → `VLLMChatModelComponent`

### Gaps (do NOT recreate)
- Ingestion flow orchestrator (single node for 5-component ingest pipeline)
- Chunk-level filtering/selection before embedding
- Entity detection / knowledge enrichment (`entity_detector.py` exists but no Langflow component)

---

## Appendix: Directory Layout

```
langflow/custom_components/
├── __init__.py
├── clinical_ingest/
│   ├── __init__.py
│   ├── data_parser.py        # ClinicalDataParser
│   ├── document_writer.py    # ClinicalDocumentWriter
│   ├── chunk_builder.py      # ClinicalChunkBuilder
│   └── neo4j_graph_builder.py # Neo4jGraphBuilder
├── query/
│   ├── __init__.py
│   ├── query_analyzer.py     # ClinicalQueryAnalyzer
│   ├── hyde_gate.py          # HyDEGateComponent
│   ├── vector_retriever.py   # VectorRetrieverComponent
│   ├── sql_retriever.py      # SQLRetrieverComponent
│   ├── graph_retriever.py    # GraphRetrieverComponent
│   ├── reranker.py           # ClinicalRerankerComponent
│   ├── context_fusion.py     # ContextFusionComponent
│   ├── prompt_builder.py     # PromptBuilderComponent
│   ├── safety_validator.py   # SafetyValidatorComponent
│   ├── memory_manager.py     # MemoryManagerComponent
│   └── query_pipeline.py     # QueryPipelineComponent
└── generation/
    └── vllm.py               # VLLMChatModelComponent
```

## References
- Langflow component skill: `.agents/skills/langflow-component-developer/SKILL.md`
- Service source: `src/`
- Data models: `src/config/models.py`
- Infrastructure clients: `src/config/clients.py`
- Qdrant payload helpers: `src/config/qdrant_payload.py`
- Qdrant schema: `schemas/qdrant_schema.yaml`
- Neo4j schema: `schemas/neo4j_schema.cypher`
- PostgreSQL schema: `schemas/postgresql_schema.sql`
- Deprecated chunk contracts: `schemas/deprecated/chunk_contracts.yaml`