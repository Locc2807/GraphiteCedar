# AGENTS.md

Four principles in one file that directly address these issues:
|Principle | Addresses|
|----------|----------|
|Think Before Coding | Wrong assumptions, hidden confusion, missing tradeoffs|
|Simplicity First | Overcomplication, bloated abstractions|
|Surgical Changes | Orthogonal edits, touching code you shouldn't|
|Goal-Driven Execution | Leverage through tests-first, verifiable success criteria|

The Four Principles in Detail

1. Think Before Coding

Don't assume. Don't hide confusion. Surface tradeoffs.

LLMs often pick an interpretation silently and run with it. This principle forces explicit reasoning:

    State assumptions explicitly — If uncertain, ask rather than guess
    Present multiple interpretations — Don't pick silently when ambiguity exists
    Push back when warranted — If a simpler approach exists, say so
    Stop when confused — Name what's unclear and ask for clarification

2. Simplicity First

Minimum code that solves the problem. Nothing speculative.

Combat the tendency toward overengineering:

    No features beyond what was asked
    No abstractions for single-use code
    No "flexibility" or "configurability" that wasn't requested
    No error handling for impossible scenarios
    If 200 lines could be 50, rewrite it

The test: Would a senior engineer say this is overcomplicated? If yes, simplify.
3. Surgical Changes

Touch only what you must. Clean up only your own mess.

When editing existing code:

    Don't "improve" adjacent code, comments, or formatting
    Don't refactor things that aren't broken
    Match existing style, even if you'd do it differently
    If you notice unrelated dead code, mention it — don't delete it

When your changes create orphans:

    Remove imports/variables/functions that YOUR changes made unused
    Don't remove pre-existing dead code unless asked

The test: Every changed line should trace directly to the user's request.
4. Goal-Driven Execution

Define success criteria. Loop until verified.

Transform imperative tasks into verifiable goals:
Instead of... 	Transform to...
"Add validation" 	"Write tests for invalid inputs, then make them pass"
"Fix the bug" 	"Write a test that reproduces it, then make it pass"
"Refactor X" 	"Ensure tests pass before and after"

For multi-step tasks, state a brief plan:

1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]

Strong success criteria let the LLM loop independently. Weak criteria ("make it work") require constant clarification.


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

All query-time Langflow components (QueryAnalyzerComponent, GraphRetriever, SQLRetriever, MemoryRetrieval, MemoryExtraction) require a `patient_ref_code` to scope retrieval to a specific patient. When writing code that calls `run_flow()` via API, Python SDK, or MCP `run_flow` tool, the agent MUST include `patient_ref_code` in the `tweaks` parameter for ALL components that expose it.

**Pattern — MCP `run_flow`**:
```python
run_flow(
    flow_id="<id>",
    input_value="What labs does patient have?",
    tweaks={
        "Clinical Query Analyzer": {"patient_ref_code": "PAT-001"},
        "Graph Retriever":       {"patient_ref_code": "PAT-001"},
        "SQL Retriever":         {"patient_ref_code": "PAT-001"},
        "Memory Retrieval":      {"patient_ref_code": "PAT-001"},
        "Memory Extraction":     {"patient_ref_code": "PAT-001"},
    }
)
```

**Pattern — REST API**:
```json
{
  "input_value": "query text",
  "tweaks": {
    "Clinical Query Analyzer": {"patient_ref_code": "PAT-001"},
    "Graph Retriever": {"patient_ref_code": "PAT-001"},
    "SQL Retriever": {"patient_ref_code": "PAT-001"},
    "Memory Retrieval": {"patient_ref_code": "PAT-001"}
  }
}
```

If the flow is wired with a single `patient_ref_code` TextInput component connected to all consumers, tweak only that TextInput node instead.

**Components needing patient_ref_code**:
- QueryAnalyzerComponent → sets `patient_scope` in analysis output (flows downstream to HybridQdrantSearch, GraphRetriever, SQLRetriever via `analysis.patient_scope`)
- GraphRetrieverComponent → fallback if analysis lacks patient_scope
- SQLRetrieverComponent → fallback if analysis lacks patient_scope
- MemoryRetrievalComponent → **skips entirely if patient_ref_code empty** (no analysis connection)
- MemoryExtractionToolComponent → **skips entirely if patient_ref_code empty**

## Autonomous Workflow
- After each coherent task or phase, inspect `git diff`, run the relevant tests/checks for that slice, stage only intentional changes, commit with a conventional message (`feat:`, `fix:`, `test:`, `refactor:`, `docs:`, `chore:`), then continue autonomously.
- Never commit secrets, `.env`, local volumes, caches, logs, generated junk, or unrelated files.
- If implementation and docs conflict, trust executable contracts/config first, then the schema files, then prose docs.

## Agent Memory (MANDATORY — survives context compression)
Harness auto-compresses context. Treat every session as memory-loss prone.
Maintain a persistent memory file at `AGENTS_MEMORY.md` (repo root, commit it).
**MUST** append a dated entry on every one of these events:
- Workaround discovered (a non-obvious fix or gotcha).
- Surprise / counter-intuitive behavior observed in tooling, deps, or services.
- Any noteworthy task outcome (what changed, where, what verified).
- Any instruction from the user that future-me must not re-learn (capture verbatim or paraphrased with high fidelity).
Format per entry: `### YYYY-MM-DD — <short title>` then bullets of facts, commands, file paths, errors, and resolutions. Be specific, not narrative.
**Before any task**, re-read the relevant section of `AGENTS_MEMORY.md` to apply past fixes. After any discovery, write it down before moving on.
Memory file is committed; redact secrets, never include raw API keys.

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
