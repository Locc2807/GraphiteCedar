<!-- STALE — replaced by .omo/plans/query-optimization.md. Do not edit. -->

# Healthcare RAG Query Flow — System Overview

## End-to-End Chat Query Pipeline

```mermaid
flowchart TD
    Start([User sends chat message]) --> CI[Chat Input built-in]

    CI -->|prompt| QA[ClinicalQueryAnalyzer]

    VLLM[vLLMModel] -->|model_output llm| QA

    subgraph LLM[LLM Sources]
        VLLM
    end

    QA -->|analysis Data| QF[QueryFusionComponent]
    CI -->|original_query Message| QF

    QF -->|search_queries DataFrame| Loop[LoopComponent]

    subgraph VSearch[Multi-Query Vector Search]
        Loop -->|item Data| HQS[HybridQdrantSearch]
        NE[NVIDIAEmbeddingsComponent] -->|embeddings Embeddings| HQS
        HQS -->|search_results DataFrame| TCV2[TypeConverterComponent]
        TCV2 -->|data_output| Loop
    end

    QA -->|analysis| SQL[SQLRetrieverComponent]
    QA -->|analysis| GR[GraphRetrieverComponent]
    MR[MemoryRetrievalComponent] -->|memory_entries DataFrame| CF

    Loop -->|done| TCV1[TypeConverterComponent]
    TCV1 -->|data_output ranked_candidates| CF[ContextFusionComponent]

    SQL -->|candidates| CF
    GR -->|evidence| CF

    CF -->|fused_context Data| UCB[UserContextBuilder]
    QA -->|analysis Data| PS[PromptSelector]
    QA -->|analysis Data| UCB

    CI -->|prompt system_prompt| PS
    PS -->|system_prompt Message| Agent[Agent LLM]
    UCB -->|user_message Message| Agent

    Agent -->|response Message| SV[SafetyValidatorToolComponent]
    CI -->|query Message| SV
    CF -->|context Data| SV
    VLLM -->|model_output llm| SV

    SV -->|validated_answer Message| CO[Chat Output built-in]
    CO --> Reply([Final answer to user])

    classDef customCmp fill:#f9f,stroke:#333,stroke-width:2px;
    classDef builtIn fill:#bbf,stroke:#333,stroke-width:1px;
    classDef data fill:#ffd,stroke:#333,stroke-width:1px;
    classDef store fill:#bfb,stroke:#333,stroke-width:2px;

    class QA,QF,HQS,SQL,GR,CF,PS,UCB,SV,MR customCmp;
    class CI,CO,Agent,VLLM,Loop,TCV1,TCV2 builtIn;
    class NE customCmp;
    class LLM data;
```

## Pipeline stages explained

### Stage 1. Query analysis
**ClinicalQueryAnalyzer** (custom component wrapping `QueryAnalyzer` SLM) with structured JSON output:
- Receives user query via `Prompt Template` built-in
- Receives LanguageModel handle from `vLLMModel`
- Extracts:
  - `user_intent` — what the user wants
  - `patient_scope` — patient ref code if applicable
  - `need_rewrite` — if query needs normalization
  - `need_hyde` — sparse/ambiguous query that needs HyDE
  - `retrieval_plan` — which retrievers to use (sql / vector / graph)
  - `intent_classification` — one of `general`, `lab_review`, `medication`, `diagnosis`, `timeline`
  - `confidence` — model self-confidence score

Output: `Data` (JSON wrapped) via `analysis` port.

### Stage 2. Query Fusion (multi-query generation)
**QueryFusionComponent** builds a `DataFrame` of search query variants:
- Always includes the original query as first row
- If `analysis.need_rewrite`: appends `rewritten_query` row
- If `analysis.need_hyde`: appends `hyde_document` row

Output: `DataFrame` with rows `{query, type, text}` → fed into `LoopComponent`.

### Stage 3. Multi-Query Vector Search Loop
A Langflow **LoopComponent** iterates over each row from Query Fusion:
- Each `item` (Data) is sent to **HybridQdrantSearch.search_query**
- **NVIDIAEmbeddingsComponent** provides the Embeddings handle (BAAI/bge-m3, 1024-dim)
- HybridQdrantSearch performs dense-only or hybrid (dense+sparse via RRF) search against Qdrant `clinical_chunks` collection
- Results (`DataFrame`) convert through **TypeConverterComponent** and accumulate back into LoopComponent
- When all queries processed, LoopComponent emits `done` through another **TypeConverterComponent** → `ranked_candidates` input of ContextFusionComponent

### Stage 4. Parallel retrieval (SQL + Graph + Memory)
Runs independently, each with `try/except` graceful degradation:

- **SQLRetrieverComponent** — Postgres SQL queries for structured facts (lab values, demographics)
- **GraphRetrieverComponent** — Neo4j `VectorCypherRetriever` or `HybridCypherRetriever` for entity/relationship evidence
- **MemoryRetrievalComponent** — Reads patient memory entries from Postgres `patient_memory` table via `patient_ref_code`

### Stage 5. Context fusion
**ContextFusionComponent** merges all retrieval sources:
- `ranked_candidates` (from vector search loop via TypeConverterComponent)
- `sql_candidates` (SQL structured facts)
- `graph_evidence` (Neo4j node/rel facts)
- `memory_entries` (patient history from Postgres)

Calls `fuse_context()` to deduplicate and organize into sections: `clinical_context`, `structured_data`, `memory_context`, `all_candidates`.

Output: `Data` via `fused_context` port.

### Stage 6. Prompt building
The flow now uses two complementary components:

- **PromptSelector** — takes `analysis` Data + a `Base Prompt` template (a `MessageTextInput` with `refresh_button=True`). The template may contain `{intent_X}` placeholders; on each refresh, `update_build_config` scans the template via regex `\{intent_(\w+)\}` and dynamically creates one `HandleInput` port per detected intent. Each prompt template (connected from a Langflow `PromptTemplate` node) supplies the text for its intent. At build time, `analysis.intent_classification` selects the matching port and replaces the `{intent_X}` placeholder in the base template.

- **UserContextBuilder** — takes `fused_context` + `analysis` Data. It formats the retrieved evidence into a Vietnamese user-context message with sections `Intent`, `Bệnh nhân`, `Bằng chứng lâm sàng`, `Dữ liệu có cấu trúc`, and `Bối cảnh bệnh nhân`.

Outputs:
- `PromptSelector.system_prompt` → Message → Agent's `system_prompt` (or `input_value`) input.
- `UserContextBuilder.user_message` → Message → Agent's `input_value` (or paired with prefix) input.

A separate built-in **Prompt Template** node provides the shared system prefix to:
- ClinicalQueryAnalyzer (`query` input)
- Agent (`input_value` / system prompt)
- SafetyValidatorToolComponent (`query` input)
- QueryFusionComponent (`original_query` input)

### Stage 7. LLM generation
**Agent** (built-in Agent component) receives:
- System prompt from `PromptSelector` → `system_prompt` (already intent-aware, with placeholders substituted)
- User context message from `UserContextBuilder` → `input_value`

Generates the medical answer.

### Stage 8. Safety validation
**SafetyValidatorToolComponent** (tool_mode=true) performs post-generation safety check:
- Uses the same **vLLMModel** for safety validation (PHI detection, hallucination check, missing disclaimer)
- Inputs: `query` (original query), `answer` (Agent response), `context` (fused context), `llm` (vLLM handle)
- If unsafe: returns revised answer with disclaimer/issues addressed
- If LLM call fails: fail-open, returns original answer unchanged

Output: `validated_answer` Message.

### Stage 9. Output
**Chat Output** (built-in) displays answer to user.

## Data contract summary

| Component | Input type | Output type | Pass-through type carrier in flow |
|-----------|-----------|-------------|------------------------------------|
| ClinicalQueryAnalyzer | Message + LanguageModel | Data | JSON via `analysis` port |
| QueryFusionComponent | Data + Message | DataFrame | Rows `{query, type, text}` |
| HybridQdrantSearch | Embeddings + Message/Data | DataFrame | Qdrant search results |
| NVIDIAEmbeddingsComponent | (config fields) | Embeddings | Embeddings handle |
| LoopComponent | DataFrame | Data | Iterates over query variants |
| TypeConverterComponent (×2) | Data | Data | Type bridging for loop |
| SQLRetrieverComponent | Data | Data | JSON via `candidates` |
| GraphRetrieverComponent | Data | Data | JSON via `evidence` |
| MemoryRetrievalComponent | StrInput | DataFrame | Memory entry rows |
| ContextFusionComponent | Data/DataFrame (×4) | Data | JSON via `fused_context` |
| PromptSelector | Data + Message (dynamic per intent) | Message | `system_prompt` (intent-selected) |
| UserContextBuilder | Data (×2) | Message | `user_message` (Vietnamese context) |
| Agent built-in | Message (×2) | Message | LLM response |
| SafetyValidatorToolComponent | Message (×2) + Data + LanguageModel | Message | Validated answer |
| ChatOutput built-in | Message | UI | Final reply |

## Edge-by-edge schema

Each port's expected data shape — must match in both producer and consumer.

### `analysis` Data (ClinicalQueryAnalyzer → QueryFusionComponent / SQLRetrieverComponent / GraphRetrieverComponent / MemoryRetrievalComponent / PromptSelector / UserContextBuilder)

```yaml
analysis:
  message: str                   # raw user query
  user_intent: str               # human-readable intent description
  patient_scope: str             # patient ref code or empty string
  need_rewrite: bool             # whether to add rewritten_query variant
  rewritten_query: str           # normalized query if need_rewrite
  need_hyde: bool                # whether to add hyde_document variant
  hyde_document: str             # hypothetical answer passage if need_hyde
  retrieval_plan:
    sql: bool
    vector: bool
    graph: bool
  intent_classification: str     # one of: general | lab_review | medication | diagnosis | timeline
  confidence: float              # 0.0–1.0
  sql_query: str                 # SQL to run for structured retrieval
  vector_query: str              # base text for vector search variants
  graph_params: dict             # param dict passed to Neo4j retrieval
  patient_ref_code: str          # explicit patient scope, mirrors patient_scope
```

### `fused_context` Data (ContextFusionComponent → UserContextBuilder, SafetyValidatorToolComponent)

```yaml
fused_context:
  clinical_context: list[str]      # merged text passages from vector + graph
  structured_data:   list[dict]    # SQL facts + graph node/rel facts (has source)
  memory_context:   list[str]      # patient memories retrieved via patient_ref_code
  all_candidates:  list[dict]    # full merged set before sectioning
```

Each candidate row in `structured_data` / `all_candidates` carries at minimum: `text`, `score`, `source` (`"sql"` | `"vector"` | `"patient_graph"`), and when available: `chunk_ref_code` (vector/sql) or `examination_ref_code` (graph).

### `system_prompt` Message (PromptSelector → Agent)

The base template provided to `PromptSelector.template` (e.g. `"You are a medical assistant. {intent_general}"`) with `{intent_<classification>}` replaced by the text of the connected PromptTemplate node for that intent. If the intent classification has no connected port, the placeholder resolves to the empty string and the fallback base template is effectively returned.

### `user_message` Message (UserContextBuilder → Agent)

Vietnamese-formatted user-context message assembled from `fused_context` + `analysis`:

```
Intent: <intent_classification>
Bệnh nhân: <patient_scope>

=== Bằng chứng lâm sàng ===
- <clinical line 1>
- <clinical line 2>

=== Dữ liệu có cấu trúc ===
- <structured item, text or dict repr>

=== Bối cảnh bệnh nhân ===
- <memory entry>
```

Empty payloads fall back to `Không có dữ liệu ngữ cảnh.`.

## Why this orchestration

1. **Multi-query vector search** — `QueryFusionComponent` generates search variants (original, rewritten, HyDE) and `LoopComponent` executes them sequentially, accumulating results. This improves recall compared to single-query search.

2. **Selector pattern for prompts** — `PromptSelector` drives `system_prompt` from `analysis.intent_classification`. Dynamic intent ports mean zero-code intent addition: just add a PromptTemplate node and a `{intent_X}` placeholder in the base template, then click refresh.

3. **No hardcoded prompts** — all system prompts live in Langflow `PromptTemplate` nodes, editable without redeployment.

4. **Async pipeline** — components run sequentially but exception-tolerant; each `try/except` allows partial failures.

5. **Shared LLM source** — single `vLLMModel` serves both ClinicalQueryAnalyzer (structured output for analysis) and SafetyValidatorToolComponent (post-generation check).

6. **NVIDIAEmbeddings dependency** — HybridQdrantSearch requires an Embeddings handle; currently `NVIDIAEmbeddingsComponent` (BAAI/bge-m3 via NVIDIA API). A local `BGE3EmbeddingsComponent` wrapping `BGEM3FlagModel` is available as a fallback.

7. **Observability** — every component logs WARNING when receiving data; pipeline returns full metadata payload (analysis + evidence + memory + safety) for audit.
