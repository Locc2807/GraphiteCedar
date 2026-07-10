<!-- VERIFIED — matches current code. Authoritative reference: .omo/plans/query-optimization.md -->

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

    CF -->|fused_context Message| PS[PromptSelector]
    QA -->|analysis Data| PS
    QA -->|analysis Data| UCB[UserContextBuilder]

    CI -->|prompt system_prompt| PS
    PS -->|system_prompt Message| Agent[Agent LLM]
    UCB -->|user_message Message| Agent

    Agent -->|response Message| SV[SafetyValidatorToolComponent]
    CI -->|query Message| SV
    CF -->|context Message| SV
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

## Pipeline Stages Explained

### Stage 1. Query Analysis
**ClinicalQueryAnalyzer** (custom component wrapping `QueryAnalyzer` SLM) with structured JSON output via `vLLMModel`:
- **Patient scoping**: receives `patient_ref_code` via **tweaks only** (single tweak point per `AGENTS.md`). The `patient_scope` field is passed into the `analysis` Data dict and consumed by all downstream retrievers.
- **Rewrite**: always generates `rewritten_query` and `hyde_document` (empty string = skip variant) — no boolean gates.
- **Retrieval plan**: `sql`, `graph` booleans control which retrievers fire. Strict rule: `sql=false ⇒ sql_query=""`, `graph=false ⇒ graph_query=""`.
- **Intent**: one of `lab_explanation`, `medication_guidance`, `disease_education`, `clinical_timeline`, `imaging_interpretation`, `general_advice`, `general`.

### Stage 2. Query Fusion (multi-query generation)
**QueryFusionComponent** builds a `DataFrame` of search query variants:
- Always includes the `original` query.
- If `rewritten_query` non-empty: appends row with `type="rewritten"`.
- If `hyde_document` non-empty: appends row with `type="hyde"`.

### Stage 3. Multi-Query Vector Search Loop
A Langflow **LoopComponent** iterates each row:
- **HybridQdrantSearch** receives (1) query text, (2) `analysis` Data for filters, (3) Embeddings handle from NVIDIAEmbeddingsComponent.
- Runs dense-only or dense+sparse hybrid (RRF fusion) against Qdrant `clinical_chunks`.
- Top-k results pass through TypeConverterComponent and accumulate back into Loop.
- On `done`: final TypeConverterComponent emits `ranked_candidates`.

### Stage 4. Parallel Retrieval (SQL + Graph + Memory)

| Component | Retrieval source | Patient scope source |
|-----------|-----------------|---------------------|
| **SQLRetrieverComponent** | PostgreSQL via SLM-generated SELECT | `analysis.patient_scope` |
| **GraphRetrieverComponent** | Neo4j via free-form Cypher | `analysis.patient_scope` |
| **MemoryRetrievalComponent** | PostgreSQL memory_profile/clinical | `analysis.patient_scope` |

All three retrievers now read `patient_scope` from the `analysis` Data exclusively. Each has `try/except` graceful degradation; empty returns are handled upstream.

### Stage 5. Context Fusion
**ContextFusionComponent** merges & deduplicates from all four sources:
- **Inputs**: `ranked_candidates`, `sql_candidates`, `graph_evidence`, `memory_entries`
- **Deduplication**: by `chunk_ref_code` → `text[:64]` fallback
- **Score-sorted**: stable descending
- **Output**: `Message` (plain text, not Data) with Vietnamese-formatted sections:

```
=== Ngữ cảnh y khoa ===
<clinical context passages>

=== Dữ liệu cấu trúc ===
<SQL/Graph structured rows>

=== Ghi chú đặc biệt ===
<patient memory entries>
```

Unchanged: `fuse_context()` logic in `src/retrieval/context_fusion.py`.

### Stage 6. Prompt Building
Two components work together:

- **PromptSelector** — takes `analysis` Data + `Base Prompt` template (with `{intent_X}` placeholders). On each UI refresh it scans for `\{intent_(\w+)\}` and dynamically creates `HandleInput` ports per detected intent. Connected PromptTemplate nodes (with `sender` = intent name) supply per-intent instructions. At build time, `analysis.intent_classification` selects the matching port and resolves placeholders.

- **UserContextBuilder** — formats fused context into a structured Vietnamese user message with sections: `Intent`, `Bệnh nhân`, `Bằng chứng lâm sàng`, `Dữ liệu có cấu trúc`, `Bối cảnh bệnh nhân`.

**Note**: ContextFusion has no `sender` responsibility. All sender-based intent routing is handled by the built-in Langflow PromptTemplate nodes connected to PromptSelector's `intent_prompts` input.

### Stage 7. LLM Generation
**Agent** (built-in Agent component) receives:
- System prompt from PromptSelector → already intent-aware, placeholders resolved
- User message from UserContextBuilder → Vietnamese-formatted clinical evidence

### Stage 8. Safety Validation
**SafetyValidatorToolComponent** (tool_mode=true):
- Takes `query` (Message), `answer` (Message), `context` (Message), `llm` (LanguageModel)
- Checks: hallucination vs. context, dangerous medical advice, missing disclaimer
- Uses same vLLMModel as analyzer
- Fail-open: returns original answer unchanged on error

### Stage 9. Output
**Chat Output** built-in displays final validated answer.

## Data Contract Summary

| Component | Input type | Output type | Key field(s) |
|-----------|-----------|-------------|--------------|
| ClinicalQueryAnalyzer | Message + LanguageModel | Data | `analysis` — contains patient_scope, intent, retrieval_plan, queries |
| QueryFusionComponent | Data + Message | DataFrame | Rows `{query, type, text}` |
| HybridQdrantSearch | Embeddings + Message/Data | DataFrame | Qdrant results with flat payload fields |
| LoopComponent | DataFrame | Data | Iterates query variants |
| SQLRetrieverComponent | Data | Data | `candidates` — reads patient_scope from analysis |
| GraphRetrieverComponent | Data | Data | `evidence` — reads patient_scope from analysis |
| MemoryRetrievalComponent | Data | DataFrame | Memory entries — reads patient_scope from analysis |
| ContextFusionComponent | Data/DataFrame (×4) | **Message** | Plain-text aggregation, no sender |
| PromptSelector | Data + Message (dynamic) | Message | Intent-resolved system prompt |
| UserContextBuilder | Data (×2) | Message | Vietnamese formatted user context |
| Agent built-in | Message (×2) | Message | LLM response |
| SafetyValidatorToolComponent | Message (×3) + LanguageModel | Message | Validated answer |

## Key Design Decisions

1. **Single patient scope entry point**: Only `ClinicalQueryAnalyzer` is tweaked with `patient_ref_code`. Downstream retrievers (SQL, Graph, Memory, Qdrant) all read `analysis.patient_scope` — no duplicate StrInputs.

2. **ContextFusion emits Message**: Structured `Data` was replaced by plain-text `Message` aggregation. The `context_builder()` method produces Vietnamese sections. No sender identity is set — sender matching lives on PromptTemplate nodes.

3. **Safety validator fail-open**: If the SLM safety check call fails, the original answer is returned unchanged rather than blocked.

4. **Async memory extraction**: `MemoryExtractionToolComponent` runs as a tool invoked by the Agent during the conversation turn — it is not part of the synchronous retrieval pipeline. After the agent answers, the tool extracts long-term facts from (query + answer) and persists them to `memory_profile`/`memory_clinical` in PostgreSQL.
