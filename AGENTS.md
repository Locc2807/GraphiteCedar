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
- OpenAI-compatible LLM and embedding base URLs default to `http://host.docker.internal:20218/v1`; embedding model defaults to `BAAI/bge-m3`.
- Docker Compose services are `api`, `postgres`, `qdrant`, `neo4j`, and `langflow`; containers reach host model services through `host.docker.internal` and Compose `extra_hosts`.
- Documented setup is `docker compose up -d postgres qdrant neo4j`, then `docker compose run --rm api python -m ingestion.init_system`, then `docker compose up -d`.
- The init command must be idempotent and create PostgreSQL tables, Neo4j constraints, and Qdrant collection `clinical_chunks`.
- The package manifest is `pyproject.toml` and the API image is built from `Dockerfile`; add real app/test commands here as they are verified rather than guessing them.


## Langflow Flow Invocation — General Guide for Agents

When an agent needs to run a Langflow flow (any flow, any component) via the REST API, Python SDK, or MCP `run_flow` tool, it MUST understand these three concepts: **tweaks**, **output_type / output_component**, and **endpoint choice**. Failing to use them correctly is the #1 cause of silent missing outputs and 500 errors.

### Endpoints (use the right one)

| Endpoint | Body fields | When to use |
|---|---|---|
| `POST /api/v1/run/<flow_id>?stream=false` | `input_value`, `input_type`, `output_type`, `output_component`, `tweaks`, `session_id` | Default — one input, filtered outputs |
| `POST /api/v1/run/advanced/<flow_id>` | `inputs: [...]`, `outputs: [...]`, `tweaks`, `stream`, `session_id` | Need multiple specific component outputs in one call, or structured multi-input |
| `POST /api/v1/flows/<flow_id>/run` | legacy | **Do NOT use** — returns 405 on most deployments |

Auth header: `x-api-key: <LANGFLOW_API_KEY>` (NOT `Authorization: Bearer`). Never attempt username/password login flow (see AGENTS_MEMORY.md — it returns 401/403).

### Tweaks — runtime overrides of component fields

Tweaks let an agent override any component's input field at runtime without editing the flow JSON.

**Structure**: `{ "<ComponentNodeId>": { "<fieldName>": <value> } }`

- **Key = component node id, not display name alone.** The node id is `<ComponentType>-<4-char-suffix>`, e.g. `"Prompt Template-II6YL"`, `"SplitText-ChkoK"`, `"ChatOutput-oTKJX"`. To discover node ids, `GET /api/v1/flows/<id>` and read `data.nodes[].id`.
- **Field names = template field names** in the component's template dict (e.g. `template`, `chunk_size`, `separator`, `input_value`, `patient_ref_code`, `model_name`). To discover field names, inspect `data.nodes[].data.node.template` keys (skip `code` and `_type`).
- **Values must be the correct type**: strings for str fields, ints for int fields, bools for bool fields. Langflow coerces some values but not all — when in doubt, match the field's declared `type`.
- **Tweaks do NOT bypass validation.** If you tweak `chunk_size=8` while `chunk_overlap` stays at `10`, the flow still returns 500 with `chunk overlap (10) > chunk size (8)`. Always check related field constraints when tweaking numeric pairs.
- **Empty required fields still fail.** A Prompt Template with `template=""` (empty) raises `expected str, got NoneType` at build time. If a component has a required field that's empty in the saved flow, the agent MUST supply a non-empty value via tweaks.

**Pattern**:
```python
# REST API
{
  "input_value": "query text",
  "input_type": "chat",
  "output_type": "chat",
  "tweaks": {
    "Prompt Template-II6YL": {"template": "Summarize the following: {input}"},
    "SplitText-ChkoK": {"chunk_size": 50, "separator": " "}
  }
}
```

### output_type — which vertices get returned

`output_type` controls which graph vertices are captured in the response. It is evaluated in the API endpoint as:

```python
outputs = [v.id for v in graph.vertices
           if output_type == "debug"
           or (v.is_output and (output_type == "any" or output_type in v.id.lower()))]
```

| Value | Returns | Use when |
|---|---|---|
| `"chat"` (default) | Only output vertices whose id contains "chat" (typically ChatOutput only) | Standard chatbot response |
| `"any"` | All vertices flagged `is_output` | Want all terminal-output components — but note: internal pipeline components (SplitText, retrievers, etc.) are usually NOT flagged `is_output`, so they won't appear |
| `"debug"` | **All vertices** (every component in the graph) | Inspecting intermediate results, debugging, capturing SplitText/retriever outputs |
| `"text"` | Output vertices whose id contains "text" | Text-output flows |

**Critical**: `"any"` does NOT mean "all components" — it means "all components flagged as output sinks." A SplitText component in the middle of a pipeline is typically NOT an output sink. To capture non-sink components, use `"debug"` or `output_component`.

### output_component — target a specific component

`output_component` takes a single component node id and restricts the response to that component only. This is the reliable way to capture a non-sink component's output without the overhead of `"debug"`.

```python
{
  "input_value": "hello",
  "output_type": "any",
  "output_component": "SplitText-ChkoK",
  "tweaks": {"Prompt Template-R8Gth": {"template": "long text here..."}}
}
```

If you need **multiple specific components** in one call, use the **advanced endpoint**:

```python
# POST /api/v1/run/advanced/<flow_id>
{
  "inputs": [{"components": [], "input_value": "hello", "type": "chat"}],
  "outputs": ["ChatOutput-oTKJX", "SplitText-ChkoK"],
  "tweaks": {...},
  "stream": false
}
```

### Response structure — where to find outputs

```
RunResponse = {
  "session_id": "...",
  "outputs": [                         # list, one per input
    {
      "inputs": {"input_value": "..."},
      "outputs": [                     # list, one per captured vertex
        {
          "component_id": "SplitText-ChkoK",
          "component_display_name": "Split Text",
          "results": {                 # final results — keyed by output name
            "dataframe": {...}
          },
          "artifacts": {               # rich artifacts — keyed by output name
            "dataframe": {
              "repr": "...",
              "raw": [                 # ← ACTUAL DATA lives here
                {"text": "chunk 1...", "template": "..."},
                {"text": "chunk 2...", "template": "..."},
              ],
              "type": "array"
            }
          }
        }
      ]
    }
  ]
}
```

- **ChatOutput**: message text is in `artifacts["message"]` (string) or `results["message"]["data"]["text"]`.
- **SplitText / Table / DataFrame components**: chunk/row data is in `artifacts["dataframe"]["raw"]` (list of dicts). The `repr` field is usually `"None"` — ignore it; use `raw`.
- **Prompt Template**: rendered text is in `artifacts["prompt"]["raw"]` (string).
- **General rule**: always look in `artifacts[<output_name>]["raw"]` for the actual payload.

### Decision checklist before calling run_flow

1. **What input does the flow need?** If the flow has a ChatInput, pass `input_value`. If it only has Prompt Templates with empty `template` fields, you MUST tweak them with non-empty values.
2. **What output do you need?** If only the final chat answer → `output_type="chat"`. If a specific component → `output_component="<id>"`. If multiple components → `/run/advanced` with `outputs=[...]`. If everything → `output_type="debug"`.
3. **What fields must you tweak?** Inspect the flow JSON for empty required fields and supply non-empty values. Check numeric pair constraints (chunk_size > chunk_overlap, etc.).
4. **Auth**: Use `x-api-key` header with `LANGFLOW_API_KEY` from `.env`. Never use username/password.

### Project-specific: Clinical RAG patient_ref_code

Patient scoping is consolidated into the **Clinical Query Analyzer** only. Downstream retrievers read `patient_scope` from the analyzer's `QueryAnalysis` output — they no longer expose their own `patient_ref_code` inputs.

```python
# Tweaking the analyzer for patient scope
tweaks = {
    "Clinical Query Analyzer": {"patient_ref_code": "PAT-001"},
}
```

If the flow is wired with a single `patient_ref_code` TextInput component connected to the analyzer, tweak that TextInput node instead (use the TextInput's node id).

**Components consuming patient_scope from analysis**:
- QueryAnalyzerComponent → sets `patient_scope` in analysis output
- GraphRetrieverComponent → reads from analysis
- SQLRetrieverComponent → reads from analysis
- HybridQdrantSearch → reads from analysis
- MemoryRetrievalComponent → reads from analysis; **skips entirely if patient_scope empty**
- MemoryExtractionToolComponent → **retains its own StrInput** (tool-mode limitation)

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
