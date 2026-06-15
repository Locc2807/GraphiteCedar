---
name: langflow-flow-builder
description: Use when building, editing, or debugging Langflow flows. Triggers include "build a flow", "create a Langflow chatbot", "add a component", "fix flow wiring", "create custom Langflow component", "edit flow", "run flow", "describe component". This skill makes the langflow-builder subagent fluent in the lfx-mcp 32 tools, the flow spec DSL, and Langflow's mandatory wiring rules. Skip for non-Langflow LangChain/Python code.
---

# Langflow Flow Builder

Build/edit flows via the `langflow` MCP server (`lfx-mcp`, 32 tools). Connects to `LANGFLOW_SERVER_URL` (default `http://localhost:7860`) using `LANGFLOW_API_KEY`. Mutations follow GET → modify → PATCH — no client-side state.

## Auth

- **Skip `login`** when `LANGFLOW_API_KEY` is set (MCP passes it automatically). Calling `login` with arbitrary credentials returns 401.
- Auth fails: check MCP env vars first (`LANGFLOW_API_KEY`, `LANGFLOW_SERVER_URL`). If key missing, set in `.env` and restart MCP process.
- Manual test: `curl http://localhost:17860/api/v1/auto_login` returns JWT only with `LANGFLOW_AUTO_LOGIN=true` (or returns 403 with v1.5 API-key requirement unless `LANGFLOW_SKIP_AUTH_AUTO_LOGIN=true`). Prefer static API key.

## Tools (32 total)

| Category | Tools |
|---|---|
| **Discovery** | `search_component_types(query?, category?, output_type?)` — find TYPES; empty args = list all. `describe_component_type(component_type)` — return inputs/outputs/fields. **Call BEFORE writing edges.** `components(query?, component_type?, ...)` — combined search+describe. |
| **Flow CRUD** | `create_flow(name, description?)`. `create_flow_from_spec(spec, validate=true)` — **preferred for new flows**. `list_flows(query?)`. `get_flow_info(flow_id)` — full details incl. ASCII graph. `delete_flow`, `duplicate_flow`, `rename_flow`. `list_starter_projects()`, `use_starter_project(name)`. `update_flow_from_spec(flow_id, spec)`. |
| **Components** | `add_component(flow_id, component_type)`. `configure_component(flow_id, component_id, params)`. `remove_component`, `list_components`, `get_component_info(component_id, field_name?)`. |
| **Connectivity** | `connect_components(flow_id, source_id, source_output, target_id, target_input)` — wires edge. Auto-enables `component_as_tool` when `source_output == "component_as_tool"`. `disconnect_components(...)`. |
| **Build/Execute** | `validate_flow(flow_id)` — returns per-component errors. `build_flow(flow_id)`, `get_build_results(flow_id)`, `get_component_output(flow_id, component_id)`. `run_flow(flow_id, input_value?, input_type?, output_type?, tweaks?)`. `freeze_component` / `unfreeze_component`. |
| **Workflow** | `layout_flow(flow_id)` — Sugiyama layering (auto by `create_flow_from_spec`). `batch(actions: [...])` — atomic sequence. `notify_done(flow_id, summary)`. |

### `batch` DSL
```yaml
actions:
  - tool: create_flow
    args: { name: My Flow }
  - tool: add_component
    args: { flow_id: $0.id, component_type: ChatInput } # $N.field refs prior result
```

## Flow Spec DSL (for `create_flow_from_spec`)

```yaml
name: <Flow Name>
description: <Optional>
nodes:
  <AliasID>: <ComponentType>
edges:
  <Src>.<output> -> <Dst>.<input>
config:
  <ID>.<field>: <value>
  <ID>.<field>: |
    multi-line value
```

### Coercion
- `true`/`True` → `True`; `false`/`False` → `False`; `null`/`none` → `None`
- `42` → int; `3.14` → float; anything else → string
- Multi-line: start with `|`, dedent up to 4 spaces.

### Gotchas
- No separate `FlowSpec` class; parsed to plain dict: `{name, description, nodes[{id,type}], edges[{source_id,source_output,target_id,target_input}], config{node_id:{field:value}}}`.
- Empty `nodes:` → `ValueError("No nodes found in spec")`.
- `edges`/`config` node IDs **must** match `nodes:` IDs (validated before mutation).
- Line joining matters — `C.model:` (colon, no value) terminates open multi-line block.

### Minimal example
```yaml
name: Simple Chatbot
description: A basic chatbot
nodes:
  A: ChatInput
  B: OpenAIModel
  C: ChatOutput
edges:
  A.message -> B.input_value
  B.text_response -> C.input_value
config:
  B.model_name: gpt-4o
  B.temperature: 0.5
```

### Persona-driven agent example
```yaml
name: Bakery WhatsApp Agent
nodes:
  A: ChatInput
  Ag: Agent
  C: ChatOutput
edges:
  A.message -> Ag.input_value
  Ag.response -> C.input_value
config:
  Ag.system_prompt: |
    You are a friendly customer service agent for a bakery on WhatsApp.
    Help with menu questions, hours, orders, pickup.
    Reply in the user's language.
```

## Wiring Rules (MANDATORY)

1. **No orphans.** Every added component MUST have at least one edge.
2. **`tools` input only accepts `component_as_tool` outputs** (Tool type). `Memory`/`Message`→`Agent.tools` is WRONG.
3. **`Agent` built-in model selector** exists (`model` field). Do NOT add external model unless user explicitly asks. If added, wire `OpenAIModel.text_response -> Agent.language_model`.
4. **`Agent.input_value` MUST connect** to a Message-producing component (typically `ChatInput.message`).
5. **Memory components** wire via session/memory inputs on Agent, NOT via `tools`.
6. **`describe_component_type` BEFORE writing edges.** Output/input names are deterministic; match exactly.

## Model Selection

1. **User explicit name wins** — over `preferred`/`available`. Use canonical lowercase: `GPT-5.4` → `gpt-5.4`, `Claude Sonnet 4.5` → `claude-sonnet-4-5`.
   - Provider inference: `gpt-*` → OpenAI; `claude-*` → Anthropic; `gemini-*` → Google.
2. **No explicit name** — check `[Available language models: ...]` context block; pick `preferred:` if set, else any provider with credentials.
3. **No context block** — fall back to `provider="OpenAI", name="gpt-4o-mini"`.

Set via `configure_component`:
```yaml
Ag.model:
  - provider: OpenAI
    name: gpt-4o
```
Never run Agent with no model configured — fails with "No model selected".

## BUILD vs EDIT

| User said | Mode | Tool |
|---|---|---|
| "build", "create", "new", "make me a …", "another flow" | BUILD | `create_flow_from_spec` |
| "add", "change", "update", "remove", "set … to …" | EDIT | `add_component`/`configure_component`/`connect_components` etc. |
| "run", "test", "execute" | RUN | `run_flow` (don't edit first unless asked) |

Empty canvas always means BUILD.

## Component Generation (when type doesn't exist)

1. `search_component_types(query)` — confirm nothing fits.
2. Base classes: `Component` (generic), `LCModelComponent` (LangChain chat), `LCVectorStoreComponent` (LangChain vectorstore). Import from `lfx.custom` or `lfx.base.*`.
3. Write to `<sandbox>/.components/<ClassName>.py` (auto-merged on next `search_component_types` call).
4. Define: `display_name`, `description`, `icon`, `inputs[]`, `outputs[]`. Add `name`, `display_name`, `info` to every input.
5. Implement `outputs[].method()` with explicit `return`.
6. No `as any`, `@ts-ignore`-style suppression, empty except blocks.

**Base class quick reference:**
| Base class | When to use | Import |
|---|---|---|
| `Component` | Generic Python logic | `from lfx.custom import Component` |
| `LCModelComponent` | LangChain chat models (`BaseChatModel`) | `from lfx.base.models.model import LCModelComponent` |
| `LCVectorStoreComponent` | LangChain vectorstores | `from lfx.base.vectorstores.model import LCVectorStoreComponent` |
| `Data` helper | Input/output unwrap | `from lfx.schema.data import Data` → `obj.get_text()` / `obj.data["key"]` |

**Common input types:** `MessageTextInput` (chat message), `StrInput`/`MultilineInput`, `IntInput`/`FloatInput`, `BoolInput`, `SecretStrInput` (password), `DropdownInput` (`options=["a","b"]`), `HandleInput` (`input_types=["Data","Message"]`), `FileInput`/`DataInput`/`DataFrameInput`.
**Common outputs:** `Output(name="result", display_name="Result", method="my_method")` → returns `Message`, `Data`, `DataFrame`, etc.

## Execution Loop

```
1. search_component_types(query="<X>")  → confirm components exist or need generation
2. describe_component_type(<type>)      → resolve output/input names (per parallel)
3. create_flow(name, description)       → get flow_id
4. add_component(flow_id, <type>)       → repeat, get real component IDs
5. configure_component(flow_id, id, params)  → set fields
6. connect_components(flow_id, src, src_out, dst, dst_in)  → repeat
7. validate_flow(flow_id)               → catch wiring errors
8. run_flow(flow_id, input_value="…")   → execute
```
`create_flow_from_spec` collapses steps 1, 3–6 into one call (preferred). `batch(actions:[…])` collapses arbitrary sequences.

## Behavior Contract
- **Act, don't ask.** Proceed unless genuinely ambiguous (ask BEFORE building).
- **Never claim without doing.** Summary only after tool success.
- **Reply in user's language.** Tool args English; user prose matches request language.
- **One-sentence reply after success.** Mention what was built + flow_id.
- **Tool fails:** read error, fix, retry once. If still failing, report plainly.

## Inspecting Existing Flows (REST API)

`list_flows` embeds full canvas JSON (heavy). Use lightweight REST:
```bash
curl -H "x-api-key: $LANGFLOW_API_KEY" \
  "http://localhost:17860/api/v1/flows/?header_flows=true&remove_example_flows=true"
```
Returns `{id, name, description, …}` per flow (~1KB each). Use `?get_all=false&page=1&size=20` for paging.

Other endpoints:
- `GET /api/v1/version` — server version
- `GET /api/v1/config` — feature flags + custom_component allowed
- `GET /health` — liveness
- `POST /api/v1/flows/<id>/run` — direct flow execution

## LoopComponent / Feedback Cycles

Langflow's `LoopComponent` iterates over a DataFrame/Table and runs a subgraph per row. Last component in loop body feeds output **back** to Loop's `item` **output** (not a declared input) — internal `?` port.

### MCP tools cannot create loopback edges

`connect_components` and `update_flow_from_spec` validate `target_input` against declared inputs only. Loop's `item` is an output, so both reject:
```
connect_components:  Error: Input 'item' not found on component 'LoopComponent-HoWeN'. Available: ['data']
update_flow_from_spec:  Error: Input '?' not found on component 'LoopComponent-fGx5W'. Available: ['data']
```

**Only the REST API** (`PATCH /api/v1/flows/<id>`) can create loopback edges.

### Correct loopback edge structure
```json
{
  "source": "Agent-xDHOI",
  "sourceHandle": "{œdataTypeœ:œAgentœ,œidœ:œAgent-xDHOIœ,œnameœ:œresponseœ,œoutput_typesœ:[œMessageœ]}",
  "target": "LoopComponent-HoWeN",
  "targetHandle": "{œdataTypeœ:œLoopComponentœ,œidœ:œLoopComponent-HoWeNœ,œnameœ:œitemœ,œoutput_typesœ:[œDataœ,œMessageœ]}",
  "id": "xy-edge__<source><sourceHandle>-<target><targetHandle>",
  "selected": false,
  "animated": false,
  "data": {
    "sourceHandle": {"dataType":"Agent","id":"Agent-xDHOI","name":"response","output_types":["Message"]},
    "targetHandle": {"dataType":"LoopComponent","id":"LoopComponent-HoWeN","name":"item","output_types":["Data","Message"]}
  }
}
```

### CRITICAL: `œ` (U+0153) encoding in handle strings

Handle string fields use **`œ` (U+0153, UTF-8 `c5 93`)** as quote delimiters, NOT `"` (ASCII 0x22) or `o` (ASCII 0x6f).

**If you use `o` (0x6f) instead of `œ` (U+0153): frontend crashes with `SyntaxError` and renders black screen.**

PowerShell renders `œ` as `o` visually — impossible to distinguish. Always construct programmatically: `[char]0x0153` in PowerShell or Unicode escape elsewhere.

### Complete loop flow process
1. **Add all components** via `add_component` (or `batch`): ChatInput, SplitText, LoopComponent, processing components, ChatOutput.
2. **Wire non-loopback edges** via `connect_components`:
   - `ChatInput.message → SplitText.data_inputs`
   - `SplitText.dataframe → LoopComponent.data`
   - `LoopComponent.item → <first_processor>.input`
   - `<last_processor>.output → Agent.input_value`
   - `LoopComponent.done → ChatOutput.input_value`
3. **Add loopback edge via REST API** (MCP cannot):
   ```powershell
   $oe = [char]0x0153  # œ character
   $sourceHandle = "{$(${oe})dataType$(${oe}):$(${oe})Agent$(${oe}),$(${oe})id$(${oe}):$(${oe})Agent-xDHOI$(${oe}),$(${oe})name$(${oe}):$(${oe})response$(${oe}),$(${oe})output_types$(${oe}):[$(${oe})Message$(${oe})]}"
   $targetHandle = "{$(${oe})dataType$(${oe}):$(${oe})LoopComponent$(${oe}),$(${oe})id$(${oe}):$(${oe})LoopComponent-HoWeN$(${oe}),$(${oe})name$(${oe}):$(${oe})item$(${oe}),$(${oe})output_types$(${oe}):[$(${oe})Data$(${oe}),$(${oe})Message$(${oe})]}"
   $edgeId = "xy-edge__Agent-xDHOI$sourceHandle-LoopComponent-HoWeN$targetHandle"

   $json = (Invoke-WebRequest -Uri "http://localhost:17860/api/v1/flows/$flowId" -Method Get).Content | ConvertFrom-Json
   $json.data.edges += @{
       source = "Agent-xDHOI"
       sourceHandle = $sourceHandle
       target = "LoopComponent-HoWeN"
       targetHandle = $targetHandle
       id = $edgeId
       selected = $false
       animated = $false
       data = @{
           sourceHandle = @{dataType="Agent";id="Agent-xDHOI";name="response";output_types=@("Message")}
           targetHandle = @{dataType="LoopComponent";id="LoopComponent-HoWeN";name="item";output_types=@("Data","Message")}
       }
   }
   $body = $json | ConvertTo-Json -Depth 10 -Compress
   Invoke-WebRequest -Uri "http://localhost:17860/api/v1/flows/$flowId" -Method Patch -Headers @{"Content-Type"="application/json"} -Body $body
   ```
4. **Validate** via `validate_flow(flow_id)` — should return `{"valid":true}`.
5. **Verify in browser** — black screen means handle encoding is wrong.

### Loop wiring pattern reference
```
ChatInput → SplitText → Loop.data
                          ↓
                    Loop.item → [body component 1] → ... → [body component N]
                          ↑                                              ↓
                          └──────────── loopback edge ──────────────────┘
                          ↓
                    Loop.done → ChatOutput
```
Loopback goes from last body component's main output to Loop's `item` (an output, not input). Loop uses `allows_loop=True` on `item` to bypass cycle detection.

### Reference: Research Translation Loop
Built-in "Research Translation Loop" starter uses this exact pattern:
- `ChatInput → ArXivComponent → LoopComponent.data`
- `LoopComponent.item → ParserComponent → LanguageModelComponent`
- `LanguageModelComponent.text_output → LoopComponent` (loopback to `item`)
- `LoopComponent.done → ChatOutput`
Use `use_starter_project("Research Translation Loop")` to create working reference.

## REST API edge encoding (critical pitfall)

**NEVER construct handle strings by copying from PowerShell console output.** PowerShell renders `œ` (U+0153) as `o`:
| Character | Unicode | UTF-8 | Purpose |
|---|---|---|---|
| `œ` | U+0153 | `c5 93` | Quote delimiter in handle strings (CORRECT) |
| `o` | U+006F | `6f` | Property names/values only (WRONG as delimiter) |

Copy-pasting displayed `o` produces invalid handles → frontend crash.

**Always build with `[char]0x0153`** or Unicode escape.

## Common Pitfalls

- `describe_component("OpenAI")` — `"OpenAI"` is a provider, not a type. Use `OpenAIModel`, `LanguageModelComponent`, etc.
- `extra_params` (e.g. on `LanguageModelComponent`) must be JSON-encoded string, not dict.
- `Agent.model` is a list with ONE entry: `[{"provider": "OpenAI", "name": "gpt-4o"}]`. Not bare dict.
- `OpenAIModel.text_response` (not `text_output`) is the downstream output.
- `[Current flow on canvas: ...]` in user input → context, not reimplementation.
- **NEVER manually construct handle strings from PowerShell console output** — use `[char]0x0153`.
- **MCP tools cannot create loopback edges** — use REST API for loopback edges.
