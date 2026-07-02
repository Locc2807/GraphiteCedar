# Healthcare RAG Query Flow — System Overview

## End-to-End Chat Query Pipeline

```mermaid
flowchart TD
    Start([User sends chat message]) --> CI[Chat Input built-in]

    CI -->|Message| QA[QueryAnalyzerComponent]

    QA -->|need_rewrite branch| RWQ[Rewritten Query]
    QA -->|HyDE check| HG[HyDEGateComponent]
    HG -->|conditional HyDE generation via LLM| HGout[Enriched Analysis Data]

    QA -->|intent_classification<br/>retrieval_plan sql/vector/graph| Plan{Plan router}

    HGout --> Plan

    Plan -->|sql=true| SQL[SQLRetrieverComponent]
    Plan -->|vector=true| VEC[VectorRetrieverComponent]
    Plan -->|graph=true| GR[GraphRetrieverComponent]

    SQL -->|SQL candidates| RR[ClinicalRerankerComponent]
    VEC -->|Vector candidates| RR

    GR -->|Graph evidence nodes/rels| CF[ContextFusionComponent]

    RR -->|Ranked candidates top-k=5| CF

    MM[MemoryManagerComponent<br/>parallel async] -->|active_memories| CF
    PG[(Postgres: chat history<br/>patient memory)] -.-> MM

    CF -->|Fused Context Data| PB[PromptBuilderComponent]

    QA -->|Analysis Data| PB
    HGout -->|Optional hyde document| PB
    RR -->|Optional reranked| PB

    subgraph Override [Optional template override slots HandleInput input_types=Message]
        TG[template_general]
        TL[template_lab_review]
        TM[template_medication]
        TD[template_diagnosis]
        TT[template_timeline]
    end

    Override -.->|wired Message / Str| PB

    PB -->|template_text Message| PT[Prompt Template built-in]
    PB -->|user_context Message| PT

    PT -->|Formatted prompt Message| LLM[Language Model component built-in or vLLM]

    LLM -->|Raw answer| SV[SafetyValidatorComponent]
    SV -->|Validated/revised answer| CO[Chat Output built-in]
    SV -.->|if unsafe rewrite| SV

    CO --> Reply([Final answer to user])

    LLM -->|answer| MM2[MemoryManagerComponent extract_and_store]
    MM2 -.->|new facts persisted| PG

    MM2 --> Done([Pipeline complete])

    classDef customCmp fill:#f9f,stroke:#333,stroke-width:2px;
    classDef builtIn fill:#bbf,stroke:#333,stroke-width:1px;
    classDef data fill:#ffd,stroke:#333,stroke-width:1px;
    classDef store fill:#bfb,stroke:#333,stroke-width:2px;

    class QA,HG,SQL,VEC,GR,RR,CF,PB,SV,MM,MM2 customCmp;
    class CI,CO,PT,LLM builtIn;
    class RWQ,HGout,Override,TG,TL,TM,TD,TT data;
    class PG store;
```

## Pipeline stages explained

### Stage 1. Query analysis
**QueryAnalyzerComponent** runs a Vietnamese SLM (small LLM) with structured output (JSON schema) to extract:
- `user_intent` — what the user wants
- `patient_scope` — patient ref code if applicable
- `need_rewrite` — if query needs normalization
- `need_hyde` — sparse/ambiguous query that needs HyDE
- `retrieval_plan` — which retrievers to use (sql / vector / graph)
- `intent_classification` — one of `general`, `lab_review`, `medication`, `diagnosis`, `timeline`
- `confidence` — model self-confidence score

Output: `Data` (JSON wrapped).

### Stage 2. HyDE gate (optional)
**HyDEGateComponent** checks `need_hyde` flag. If true AND `hyde_document` empty:
- Calls LLM to generate 3-5 sentence hypothetical clinical doc
- Writes it back into the analysis Data
- Otherwise pass-through unchanged

### Stage 3. Parallel retrieval
**Plan router** branches on retrieval_plan flags. Each enabled retriever runs independently with `try/except` graceful degradation:
- **SQLRetrieverComponent** — Postgres SQL queries for structured facts (lab values, demographics)
- **VectorRetrieverComponent** — Qdrant semantic similarity (clinical chunks, embeddings)
- **GraphRetrieverComponent** — Neo4j `VectorCypherRetriever` or `HybridCypherRetriever` for entity/relationship evidence

### Stage 4. Reranking
**ClinicalRerankerComponent** takes user query + combined SQL + Vector candidates, calls NVIDIA cross-encoder `/reranking` endpoint, returns top-k=5 candidates with reranker_score metadata. Graceful fallback: if reranker API fails, keep original order.

### Stage 5. Memory + Context fusion
- **MemoryManagerComponent** reads active patient memories from Postgres `patient_memory` table (parallel async)
- **ContextFusionComponent** merges:
  - ranked candidates (clinical evidence)
  - graph evidence (Neo4j node/rel facts)
  - memory entries (patient history facts)
  into single `fused_context` Data with sections: `clinical_context`, `structured_data`, `memory_context`, `all_candidates`.

### Stage 6. Prompt building (SELECTOR pattern)
**PromptBuilderComponent** receives:
- `analysis` Data (intent_classification drives template choice)
- `fused_context` Data (evidence feeds user message)

Per intent, checks 5 optional HandleInput slots:
- `template_general`, `template_lab_review`, `template_medication`, `template_diagnosis`, `template_timeline`

If a slot is wired (from upstream PromptTemplate component or installed input), use it (Message or string). Else fall back to hardcoded Vietnamese prompt via `select_intent_template()`.

Both outputs (template_text + user_context) wire into a built-in **Prompt Template** component for variable interpolation:
- `template_text` → `template` field
- `user_context` → `user_prompt` field (or appended)

### Stage 7. LLM generation
The built-in `Language Model` component or custom vLLM component receives formatted prompt and returns Medical answer.

### Stage 8. Safety validation
**SafetyValidatorComponent** runs PHI detection / hallucination check / PII filter. If unsafe returns revised answer.

### Stage 9. Memory storage
**MemoryManagerComponent.extract_and_store** uses LLM against query+answer to extract stable patient facts → store in `patient_memory` table.

### Stage 10. Output
**Chat Output** (built-in) displays answer to user. All evidence metadata exposed via pipeline response (analysis, candidates, memories, safety).

## Data contract summary

| Component | Input type | Output type | Pass-through type carrier in flow |
|-----------|-----------|-------------|------------------------------------|
| QueryAnalyzerComponent | Message | Data | JSON |
| HyDEGateComponent | Data | Data | JSON |
| SQLRetrieverComponent | Data (analysis) | Data | JSON |
| VectorRetrieverComponent | Data (analysis) | Data | JSON |
| GraphRetrieverComponent | Data (analysis) | Data | JSON |
| ClinicalRerankerComponent | Message + Data | Data | JSON |
| MemoryManagerComponent | StrInput | Data | JSON |
| ContextFusionComponent | Data (×3) | Data | JSON |
| PromptBuilderComponent | Data (×2) | Message (×2) | template_text + user_context |
| PromptTemplate built-in | Message (×2) | Message | formatted prompt |
| LanguageModel | Message | Message | answer |
| SafetyValidatorComponent | Message + Message + Data | Message | validated answer |
| ChatOutput built-in | Message | UI | final reply |

## Why this orchestration

1. **Selector pattern** for prompts — keeps business logic in `clinical_rag.retrieval.prompt_builder` as pure Python helpers (testable without Langflow), exposes only I/O in component.
2. **Async pipeline** — components run sequentially but exception-tolerant; each `try/except` allows partial failures.
3. **Observability** — every component logs WARNING when receiving data; pipeline returns full metadata payload (analysis + evidence + memory + safety) for audit.
4. **Backward compat** — unwired template slots = hardcoded fallback. Existing flows keep working.
5. **Type-safe wiring** — all Data outputs validate to JSON spec; Message outputs handle empty input gracefully.
