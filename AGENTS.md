## Library/Bundle Lookup Rules (FIRST TIER — DO BEFORE WRITING CODE)
1. **Web search first.** Before assuming an external lib/API/component does not exist or works a certain way, fire a web search (official docs, GitHub, Context7). Surface what already exists. Never guess capabilities.
2. **If you find an existing solution, USE IT.** Custom code is last resort.

## Dependency Resolution Priority
When integrating external services (vector stores, LLMs, embedders, databases), resolve in this order:
1. **Langflow built-in component** — highest priority, use within Langflow flows/custom components
2. **Langchain** — for Python code outside Langflow, prefer langchain integrations
3. **Python SDK/library** — official client library (e.g., `openai`, `qdrant-client`)
4. **Write custom from scratch** — last resort, only when nothing above fits

## Environment And Runtime
- All endpoints, credentials, image versions, collection names, and model names must come from `.env`/`.env.example`; do not hard-code them in code or Compose.
- OpenAI-compatible LLM and embedding base URLs default to `http://host.docker.internal:20128/v1`; embedding model defaults to `BAAI/bge-m3`.
- Docker Compose services are `api`, `postgres`, `qdrant`, `neo4j`, and `langflow`; containers reach host model services through `host.docker.internal` and Compose `extra_hosts`.
- Documented setup is `docker compose up -d postgres qdrant neo4j`, then `docker compose run --rm api python -m clinical_rag.init_system`, then `docker compose up -d`.
- The init command must be idempotent and create PostgreSQL tables, Neo4j constraints, and Qdrant collection `clinical_chunks`.
- No package manifest or Dockerfile exists yet; add real app/test commands with the implementation rather than guessing them here.


## Langflow Flow Execution — patient_ref_code Required

Patient scoping is now consolidated into the **Clinical Query Analyzer** only. Downstream retrievers (GraphRetriever, SQLRetriever, HybridQdrantSearch, MemoryRetrieval) read `patient_scope` from the analyzer's `QueryAnalysis` output — they no longer expose their own `patient_ref_code` inputs.

When calling `run_flow()` via API, Python SDK, or MCP `run_flow` tool, only the `Clinical Query Analyzer` component needs a `patient_ref_code` tweak:

**Pattern — MCP `run_flow`**:
```python
run_flow(
    flow_id="<id>",
    input_value="What labs does patient have?",
    tweaks={
        "Clinical Query Analyzer": {"patient_ref_code": "PAT-001"},
    }
)
```

**Pattern — REST API**:
```json
{
  "input_value": "query text",
  "tweaks": {
    "Clinical Query Analyzer": {"patient_ref_code": "PAT-001"}
  }
}
```

If the flow is wired with a single `patient_ref_code` TextInput component connected to the analyzer, tweak only that TextInput node instead.

**Components consuming patient_scope from analysis**:
- QueryAnalyzerComponent → sets `patient_scope` in analysis output (flows downstream to HybridQdrantSearch, GraphRetriever, SQLRetriever, MemoryRetrieval via `analysis.patient_scope`)
- GraphRetrieverComponent → reads from analysis
- SQLRetrieverComponent → reads from analysis
- HybridQdrantSearch → reads from analysis
- MemoryRetrievalComponent → reads from analysis; **skips entirely if patient_scope empty**
- MemoryExtractionToolComponent → **retains its own StrInput** (tool-mode limitation; cannot rely on analysis handle)

## Autonomous Workflow
- After each coherent task or phase, inspect `git diff`, run the relevant tests/checks for that slice, stage only intentional changes, commit with a conventional message (`feat:`, `fix:`, `test:`, `refactor:`, `docs:`, `chore:`), then continue autonomously.
- Never commit secrets, `.env`, local volumes, caches, logs, generated junk, or unrelated files.
- If implementation and docs conflict, trust executable contracts/config first, then the schema files, then prose docs.

## Agent Memory (MANDATORY — survives context compression)
- Harness auto-compresses context. Treat every session as memory-loss prone.
- Maintain a persistent memory file at `AGENTS_MEMORY.md` (repo root, commit it).
- **MUST** append a dated entry on every one of these events:
  - Workaround discovered (a non-obvious fix or gotcha).
  - Surprise / counter-intuitive behavior observed in tooling, deps, or services.
  - Any noteworthy task outcome (what changed, where, what verified).
  - Any instruction from the user that future-me must not re-learn (capture verbatim or paraphrased with high fidelity).
- Format per entry: `### YYYY-MM-DD — <short title>` then bullets of facts, commands, file paths, errors, and resolutions. Be specific, not narrative.
- **Before any task**, re-read the relevant section of `AGENTS_MEMORY.md` to apply past fixes. After any discovery, write it down before moving on.
- Memory file is committed; redact secrets, never include raw API keys.
