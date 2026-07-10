# Langflow Components — Built-in Catalog & Custom Inventory

> Purpose: check before creating any new component.
> Primary focus: **built-in Langflow components** to prefer for reuse.
> Custom components (project-specific) are listed in the appendix as a quick reference, not as the source of truth — read individual `langflow/custom_components/**/*.py` for full logic.

---

## 1. Built-in Langflow Components — Reuse First

> This section lists categories/components already shipped with Langflow. **Always prefer these** before writing custom components. Use `/langflow <component-name>` or `component_search` to confirm.

### 1.1 Inputs

| Component | Purpose | Output |
|---|---|---|
| `ChatInput` | Capture user message in chat flows | `Message` |
| `TextInput` | Free-form text input | `Message` |
| `FileLoader` / Read File | Load file content | `Message` (raw bytes/text) |
| `URL` | Fetch URL content | `Message` |
| `JSONInput` | Manual JSON payload | `Data` |

### 1.2 Models

| Component | Purpose | Output |
|---|---|---|
| `LanguageModelComponent` | Generic LLM provider (OpenAI, Anthropic, etc.) | `LanguageModel` |
| `OpenAIModel` | OpenAI chat model | `LanguageModel` |
| `OpenAIEmbeddings` | Embedding generation | `Embeddings` |
| `AnthropicModel` | Anthropic chat model | `LanguageModel` |
| `ChatOpenAI` (via `VLLMChatModelComponent` for vLLM) | Local/self-hosted OpenAI-compatible model | `LanguageModel` |

### 1.3 Processing

| Component | Purpose | Output |
|---|---|---|
| `PromptTemplate` | Build prompt via `{variable}` substitution | `Message` |
| `StructuredOutput` | Force schema-typed output | `Data` / `Table` |
| `Parser` | Parse LLM output into text/JSON/structured | `Message` / `Data` |
| `Agent` | Tool-using LLM orchestrator | `Message` |
| `ConditionalRouter` / `IfElse` | Branching logic | `Message` |
| `BatchRun` | Loop over inputs | per-iteration output |

### 1.4 Vector Stores (require embeddings + collection config)

| Component | Backend |
|---|---|
| `QdrantVectorStoreComponent` | Qdrant (replaces custom `QdrantUpserter`) |
| `ChromaVectorStoreComponent` | Chroma |
| `PineconeVectorStoreComponent` | Pinecone |
| `WeaviateVectorStoreComponent` | Weaviate |
| `FAISSVectorStoreComponent` | FAISS |

### 1.5 Defaults & Common Patterns

- For ingestion: `FileLoader | Parser → ClinicalDataParser → split → embed (OpenAIEmbeddings) → store (QdrantVectorStoreComponent)`.
- For RAG: `ChatInput → PromptTemplate → LanguageModel`.
- For structured extraction: `ChatInput → StructuredOutput (with response_format schema) → Parser → downstream`.
- For loops: `BatchRunComponent` / `LoopComponent` over a list input.
- For dynamic variable slots (prompt template): `UpdateTemplate` + `DefaultPromptField` — see `lfx.components.models_and_agents.prompt`.

### 1.6 Adapter Lookup (How to find more)

- Inside the Langflow container: `python -c "from lfx import components; print([n for n in dir(components) if 'Q' in n][:20)])"`.
- Or call `component_search` MCP tool with a category filter (`"models"`, `"inputs"`, `"outputs"`, `"agents"`, etc.).

---

## 2. Custom Components — Appendix (Subsidiary Reference)

> Quick map of project-specific custom components. **Not authoritative** — see individual files at `langflow/custom_components/<domain>/<component>.py` for full logic, IO contracts, and recent notes.

### 2.1 Domain: `clinical_ingest` — Ingestion Pipeline

3-branch parallel pipeline: Read File → Parser → (ChunkBuilder→Qdrant | Neo4jGraphBuilder | DocWriter→PG). Built-in `OpenAIEmbeddings` + `QdrantVectorStoreComponent` replace custom embedder/upserter.

- **ClinicalDataParser** — `langflow/custom_components/clinical_ingest/data_parser.py`. Wraps `parsings.parser.parse_clinical_json` + `normalizer.normalize_bundle`. Data → Data.
- **ClinicalDocumentWriter** — `document_writer.py`. PG persist `file_ref_code` + `NormalizedClinicalBundle`. Required because built-in SQL is read-only.
- **ClinicalChunkBuilder** — `chunk_builder.py`. `build_chunks(bundle)` → 7 chunk types. Data → Data.
- **Neo4jGraphBuilder** — `neo4j_graph_builder.py`. `build_graph_projection` + `Neo4jClient.upsert_patient_graph`. Data → Data.

### 2.2 Domain: `query` — Retrieval Pipeline

`Query → Analyze → (HyDE) → Retrieve [Vector | SQL | Graph] → Rerank → Fuse → Build Prompt → Validate → Memory → Answer`

- **ClinicalQueryAnalyzer** — `langflow/custom_components/query/query_analyzer.py`. SLM structured output; produces `QueryAnalysis`. Message → Data.
- **HyDEGateComponent** — `hyde_gate.py`. Conditional HyDE document generation. Data → Data.
- **VectorRetrieverComponent** — `vector_retriever.py`. Qdrant hybrid search via `VectorRetriever`. Data → Data.
- **SQLRetrieverComponent** — `sql_retriever.py`. SELECT-only PG retrieval (custom — built-in SQL has no safe-DDL guards). Data → Data.
- **GraphRetrieverComponent** — `graph_retriever.py`. Predefined Cypher patterns via `GraphRetriever`. Data → Data.
- **ClinicalRerankerComponent** — `reranker.py`. Cross-encoder rerank via `retrieval.reranker.Reranker` (NVIDIA API). Message + Data → Data.
- **ContextFusionComponent** — `context_fusion.py`. Dedup + sort + assemble `clinical_context`, `structured_data`, `memory_context`. Data → Data.
- **PromptBuilderComponent** — `prompt_builder.py`. Intent → Vietnamese system prompt selector with 5 optional `template_{intent}` HandleInput slots for upstream PromptTemplate wiring. Unwired = hardcoded fallback. Data → Message x2.
- **SafetyValidatorComponent** — `safety_validator.py`. SLM hallucination/medical-advice/disclaimer check. Fail-open. Message + Data → Message.
- **MemoryManagerComponent** — `memory_manager.py`. PG-backed memory CRUD via `MemoryManager`. Data → Data.
- **QueryPipelineComponent** — `query_pipeline.py`. God-component wrapping `QueryPipeline.answer()`. Message → Message (loses intermediates).

### 2.3 Domain: `generation` — LLM

- **VLLMChatModelComponent** — `langflow/custom_components/generation/vllm.py`. Langflow `LCModelComponent` subclass targeting local vLLM (default `http://host.docker.internal:20128/v1`, model `BAAI/bge-m3`). Returns `LanguageModel`.

---

## 3. Supporting Service Modules (`src/`)

Quick lookup for service logic that custom components wrap. Authoritative details at each module's docstring.

### 3.1 Data Models (`src/config/models.py`)

`QueryAnalysis`, `RetrievalPlan`, `ParsedClinicalFile`, `NormalizedClinicalBundle`, `ClinicalChunk`, `RetrievalCandidate`, `GraphEvidence`, `MemoryEntry`, `EntityMention`.

### 3.2 Infrastructure Clients (`src/config/clients.py`)

`LLMClient` (OpenAI SDK), `EmbeddingClient` (BGE-m3 via vLLM/OpenAI SDK), `QdrantClient`, `Neo4jClient`, `PostgresRepository` (in `ingestion/`), `LangflowClient`.

### 3.3 Retrieval Pipeline Services (`src/retrieval/`)

- `retrieval.query_analyzer` → `QueryAnalyzer`
- `retrieval.vector_retriever` → `VectorRetriever`
- `retrieval.sql_retriever` → `SQLRetriever`
- `retrieval.graph_tools` → `GraphRetriever`
- `retrieval.reranker` → `Reranker`
- `retrieval.context_fusion` → `fuse_context`
- `retrieval.prompt_builder` → `select_intent_template`, `build_user_context`
- `retrieval.safety_validator` → `SafetyValidator`
- `retrieval.memory_manager` → `MemoryManager`
- `retrieval.query_pipeline` → `QueryPipeline`
- `retrieval.normalize` → payload coercion helpers

### 3.4 Ingestion Services (`src/ingestion/`)

- `ingestion.chunks` → `build_chunks`
- `ingestion.neo4j_mapper` → `build_graph_projection`
- `ingestion.postgres_repo` → `PostgresRepository`
- `ingestion.entity_detector` → (no custom component wrapper yet)

### 3.5 Configuration (`src/config/`)

- `config.qdrant_payload` → `make_qdrant_point_id()`, `build_qdrant_payload()`
- `config.clients` → all infrastructure clients
- `config.models` → all data models
- `config.config` → `Settings` (Pydantic, env-driven)

---

## 4. Component Interconnection Map (Quick Reference)

### Ingestion Flow
```
Read File (built-in)
  → ClinicalDataParser
      ├→ ClinicalDocumentWriter → [PG]
      ├→ ClinicalChunkBuilder → QdrantVectorStoreComponent (built-in) + OpenAIEmbeddings (built-in) → [Qdrant]
      └→ Neo4jGraphBuilder → [Neo4j]
```

### Retrieval Flow
```
User Query → ClinicalQueryAnalyzer → HyDEGateComponent → VectorRetrieverComponent
                                                          → SQLRetrieverComponent
                                                          → GraphRetrieverComponent
                                             → ClinicalRerankerComponent
                                             → ContextFusionComponent
                                             → PromptBuilderComponent (System + User)
                                             → [LLM / Agent → Chat Output]
                                             → SafetyValidatorComponent
                                             → Final Answer

MemoryManagerComponent reads/writes [PG Memory Tables] in parallel
```

### All-in-One (fallback)
```
User Query → QueryPipelineComponent → Final Answer
              (entire pipeline internally)
```

---

## 5. Reuse Guidelines (Decision Tree)

**Before creating a new Langflow component**, check:
1. **Built-in component exists?** → use it; see §1 Built-in Catalog.
2. **Custom component exists at `langflow/custom_components/<domain>/<name>.py`?** → use it; see §2 Appendix map.
3. **Service module exists at `src/<module>.py`?** → wrap it as a thin custom component rather than copy logic.
4. **None of the above?** → create. Follow the skill (`SKILL.md`): thin wrapper, modern `lfx.*` imports, `Message`/`Data` contracts, I/O adapter only — keep business logic in `src/<service>`.

### Anti-patterns to refuse
- Recreating built-in components (embedder, vector store, parser) as custom ones.
- Hardcoding business logic inside the Langflow wrapper.
- Returning plain `dict` / `str` instead of `Message` / `Data` / `JSON` at output ports.
- Storing secrets, prompts, or schemas outside `.env` / `schemas/`.

---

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
