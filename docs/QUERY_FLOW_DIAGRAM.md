# Healthcare RAG Query Flow — System Overview

## End-to-End Chat Query Pipeline

```mermaid
flowchart TD
    Start([User sends chat message]) --> CI[Chat Input built-in]

    CI -->|Message| PT[Prompt Template built-in]

    PT -->|prompt| QA[ClinicalQueryAnalyzer]

    VLLM[vLLMModel] -->|model_output llm| QA

    subgraph LLM[LLM Sources]
        VLLM
    end

    QA -->|analysis Data| QF[QueryFusionComponent]
    PT -->|original_query Message| QF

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

    CF -->|fused_context Data| PB[PromptBuilderComponent]
    QA -->|analysis Data| PB

    PT -->|prompt system_prompt| Agent[Agent LLM]
    PB -->|user_context Message| Agent

    Agent -->|response Message| SV[SafetyValidatorToolComponent]
    PT -->|query Message| SV
    CF -->|context Data| SV
    VLLM -->|model_output llm| SV

    SV -->|validated_answer Message| CO[Chat Output built-in]
    CO --> Reply([Final answer to user])

    classDef customCmp fill:#f9f,stroke:#333,stroke-width:2px;
    classDef builtIn fill:#bbf,stroke:#333,stroke-width:1px;
    classDef data fill:#ffd,stroke:#333,stroke-width:1px;
    classDef store fill:#bfb,stroke:#333,stroke-width:2px;

    class QA,QF,HQS,SQL,GR,CF,PB,SV,MR customCmp;
    class CI,CO,PT,Agent,VLLM,Loop,TCV1,TCV2 builtIn;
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
**PromptBuilderComponent** (old monolithic, display_name "Prompt Selector"):
- Receives `fused_context` + `analysis` Data
- Builds the user context message (Vietnamese) with intent, patient scope, clinical evidence, structured data, and memory context
- Output: `user_context` Message → Agent's `system_prompt` input

> **Note:** The codebase now contains `PromptSelector` + `UserContextBuilder` components (`langflow/custom_components/prompt/`) designed to replace this monolithic component with a dynamic intent-port pattern. Swap in the Langflow UI once the container restarts.

A separate built-in **Prompt Template** node provides the shared system prefix to:
- ClinicalQueryAnalyzer (`query` input)
- Agent (`input_value` / system prompt)
- SafetyValidatorToolComponent (`query` input)
- QueryFusionComponent (`original_query` input)

### Stage 7. LLM generation
**Agent** (built-in Agent component) receives:
- System prefix from `Prompt Template` → `input_value`
- User context from `PromptBuilderComponent` → `system_prompt`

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
| PromptBuilderComponent | Data (×2) | Message | `user_context` |
| Agent built-in | Message (×2) | Message | LLM response |
| SafetyValidatorToolComponent | Message (×2) + Data + LanguageModel | Message | Validated answer |
| ChatOutput built-in | Message | UI | Final reply |

## Why this orchestration

1. **Multi-query vector search** — `QueryFusionComponent` generates search variants (original, rewritten, HyDE) and `LoopComponent` executes them sequentially, accumulating results. This improves recall compared to single-query search.

2. **Selector pattern for prompts** — `PromptBuilderComponent` feeds into Agent's `system_prompt`. Future state will use `PromptSelector` with dynamic intent ports for zero-code intent addition.

3. **No hardcoded prompts** — all system prompts live in Langflow `PromptTemplate` nodes, editable without redeployment.

4. **Async pipeline** — components run sequentially but exception-tolerant; each `try/except` allows partial failures.

5. **Shared LLM source** — single `vLLMModel` serves both ClinicalQueryAnalyzer (structured output for analysis) and SafetyValidatorToolComponent (post-generation check).

6. **NVIDIAEmbeddings dependency** — HybridQdrantSearch requires an Embeddings handle; currently `NVIDIAEmbeddingsComponent` (BAAI/bge-m3 via NVIDIA API). A local `BGE3EmbeddingsComponent` wrapping `BGEM3FlagModel` is available as a fallback.

7. **Observability** — every component logs WARNING when receiving data; pipeline returns full metadata payload (analysis + evidence + memory + safety) for audit.
