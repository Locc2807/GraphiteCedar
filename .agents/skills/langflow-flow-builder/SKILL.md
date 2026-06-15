---
name: langflow-flow-builder
description: Use when building, editing, or debugging Langflow flows. Triggers include "build a flow", "create a Langflow chatbot", "add a component", "fix flow wiring", "create custom Langflow component", "edit flow", "run flow", "describe component". This skill makes the langflow-builder subagent fluent in the lfx-mcp 32 tools, the flow spec DSL, and Langflow's mandatory wiring rules. Skip for non-Langflow LangChain/Python code.
---

# Langflow Flow Builder

Build and edit Langflow flows via the `langflow` MCP server (shipped as `lfx-mcp`, 32 tools, version `1.28.0`). The server connects to a live Langflow REST API at `LANGFLOW_SERVER_URL` (default `http://localhost:7860`) using `LANGFLOW_API_KEY`. All flow mutations are GET → modify → PATCH on the server — no in-memory state in the client.

## Auth

`login` is **only required when `LANGFLOW_API_KEY` is NOT set**. In this project, `LANGFLOW_API_KEY` lives in `.env` (e.g. `LANGFLOW_API_KEY=sk-...`) and is injected as the MCP server's env via `mcp.json`. The MCP server passes it on every request, so **skip `login` entirely** — calling it with arbitrary username/password returns `401` and wastes a round-trip.

When auth fails unexpectedly:
1. First check the MCP server env vars (`LANGFLOW_API_KEY`, `LANGFLOW_SERVER_URL`) — not the server's user database.
2. If the API key is missing/empty, set it in `.env` and restart the MCP server process (Claude Desktop: quit and relaunch; opencode: restart session).
3. To test auth outside the MCP, `curl http://localhost:17860/api/v1/auto_login` returns a fresh JWT only when `LANGFLOW_AUTO_LOGIN=true`; with the v1.5 API-key requirement, this endpoint returns `403` unless `LANGFLOW_SKIP_AUTH_AUTO_LOGIN=true`. Use the static API key instead.

## Tools (32 total)

Discovery:
- `search_component_types(query?, category?, output_type?)` — find component TYPES by name/category/output type. Empty args = list all.
- `describe_component_type(component_type)` — return inputs, outputs, fields, advanced fields. Call BEFORE building edges.
- `components(query?, component_type?, category?, output_type?)` — combined search+describe.

Flow CRUD:
- `create_flow(name, description?)` — empty flow on server.
- `create_flow_from_spec(spec, validate=true)` — **build entire flow from one text spec**. Preferred for new flows.
- `list_flows(query?)` — list flows with summaries. **Use `?header_flows=true` on the REST endpoint for lightweight listing** — default response embeds full canvas JSON (4MB+ for 35 flows).
- `get_flow_info(flow_id)` — full details incl. ASCII graph.
- `delete_flow`, `duplicate_flow`, `rename_flow` — obvious.
- `list_starter_projects()`, `use_starter_project(name, new_name?)` — official starters.
- `update_flow_from_spec(flow_id, spec)` — replace existing flow preserving ID.

Component ops on a flow:
- `add_component(flow_id, component_type)` — returns the new component's real server-assigned ID.
- `configure_component(flow_id, component_id, params)` — set multiple fields at once; values coerced.
- `remove_component`, `list_components`, `get_component_info(component_id, field_name?)`.

Connectivity:
- `connect_components(flow_id, source_id, source_output, target_id, target_input)` — wires an edge. Auto-enables `component_as_tool` tool mode when `source_output == "component_as_tool"`.
- `disconnect_components(flow_id, source_id, target_id, source_output, target_input)`.

Build/execute:
- `validate_flow(flow_id)` — server-side graph build; returns per-component errors.
- `build_flow(flow_id)`, `get_build_results(flow_id)`, `get_component_output(flow_id, component_id)`.
- `run_flow(flow_id, input_value?, input_type?, output_type?, tweaks?)` — execute.
- `freeze_component` / `unfreeze_component` — skip on re-run.

Workflow helpers:
- `layout_flow(flow_id)` — Sugiyama layering (auto-applied by `create_flow_from_spec`).
- `batch(actions: [...])` — atomic sequence of tool calls, see below.
- `notify_done(flow_id, summary)` — emit completion event.

### `batch` action DSL

The `batch` tool runs multiple actions in one transaction. Each action references prior results by `$N.field`:

```yaml
actions:
  - tool: create_flow
    args:
      name: My Flow
  # $0.id refers to the result of action 0
  - tool: add_component
    args:
      flow_id: $0.id
      component_type: ChatInput
  # $2.id refers to the new component (action index 2)
```

## Flow Spec DSL (for `create_flow_from_spec`)

```
name: <Flow Name>
description: <Optional>

nodes:
  <AliasID>: <ComponentType>
  ...

edges:
  <Src>.<output> -> <Dst>.<input>
  ...

config:
  <ID>.<field>: <value>
  <ID>.<field>: |
    multi-line value
```

### Coercion rules (single-line config values)

| Input | Coerced to |
|---|---|
| `true`, `True` | `True` |
| `false`, `False` | `False` |
| `null`, `none` | `None` |
| `42` (digits only) | `42` int |
| `3.14`, `0.5` | `3.14` float |
| anything else | string |

Multi-line values start with `|` and dedent up to 4 leading spaces.

### DSL gotchas

- **No separate `FlowSpec` class** — the parsed result is a plain dict: `{name, description, nodes[{id,type}], edges[{source_id,source_output,target_id,target_input}], config{node_id:{field:value}}}`.
- Empty `nodes:` raises `ValueError("No nodes found in spec")`.
- Node IDs in `edges:` and `config:` MUST match IDs in `nodes:` — `validate_spec_references()` runs before any mutation.
- Line joining matters — `C.model:` (colon, no value) terminates any open multi-line block.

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

## Wiring Rules (MANDATORY — broken flows otherwise)

1. **No orphans.** Every component added MUST have at least one edge. Don't add what has no role.
2. **`tools` input only accepts `component_as_tool` outputs** (Tool type). Memory/Message→`Agent.tools` is WRONG. Don't guess — `describe_component_type` first.
3. **`Agent` has a built-in model selector** (the `model` field). Do NOT add an external model component unless the user explicitly asks. If you do add one, wire `OpenAIModel.text_response -> Agent.language_model`.
4. **`Agent.input_value` MUST connect** to a Message-producing component (typically `ChatInput.message`).
5. **Memory components** wire via session/memory inputs on the Agent, NOT via `tools`.
6. **`describe_component_type` BEFORE writing edges.** Output/input names are deterministic; match exactly.

## Model Selection Rules

When a flow contains an `Agent` (or any model-needing component) and will be RUN:

1. **User explicit model name wins** — even over a `preferred`/`available` model. Use canonical lowercase model id (e.g., `GPT-5.4` → `gpt-5.4`, `Claude Sonnet 4.5` → `claude-sonnet-4-5`).
   - Provider inference: `gpt-*` → OpenAI; `claude-*` → Anthropic; `gemini-*` → Google Generative AI.
2. **No explicit name** — check `[Available language models: ...]` context block; pick `preferred:` if set, else any provider with credentials configured.
3. **No context block at all** — fall back to `provider="OpenAI", name="gpt-4o-mini"`.

Set via `configure_component`:
```yaml
Ag.model:
  - provider: OpenAI
    name: gpt-4o
```

NEVER run an Agent with no model configured — fails with "No model selected".

## BUILD vs EDIT decision

| User said | Mode | Tool |
|---|---|---|
| "build", "create", "new", "make me a …", "another flow" | BUILD | `create_flow_from_spec` |
| "add", "change", "update", "remove", "set … to …" | EDIT | `add_component`/`configure_component`/`connect_components` etc. |
| "run", "test", "execute" | RUN | `run_flow` (don't edit first unless asked) |

Empty canvas always means BUILD (no other option).

## Component Generation

When a component TYPE doesn't exist for the user's need:

1. `search_component_types(query)` — confirm nothing fits.
2. Use lfx's `LCModelComponent` / `LCCompressorComponent` base classes if it's a LangChain wrapper; otherwise extend `Component` from `lfx.custom`.
3. Write the class to `<sandbox>/.components/<ClassName>.py`. The user-overlay registry auto-merges it on next `search_component_types` call.
4. Define only `display_name`, `description`, `icon`, `inputs[]`, `outputs[]`. Add `name`, `display_name`, `info` to every input.
5. Implement the `outputs[].method()` function with explicit `return`.
6. Avoid `as any`, `@ts-ignore`-style suppression, empty except blocks.

**Base class quick reference:**

| Base class | When to use | Import |
|---|---|---|
| `Component` | Generic Python logic | `from lfx.custom import Component` |
| `LCModelComponent` | LangChain chat models (`BaseChatModel`) | `from lfx.base.models.model import LCModelComponent` |
| `LCVectorStoreComponent` | LangChain vectorstores | `from lfx.base.vectorstores.model import LCVectorStoreComponent` |
| `Data` helper | Input/output unwrap | `from lfx.schema.data import Data`, then `obj.get_text()` / `obj.data["key"]` |

**Common input types** (full 27-type catalog in `LangflowComponentAPI.md`):

- `MessageTextInput` — chat message
- `StrInput` / `MultilineInput` — string
- `IntInput` / `FloatInput` — numeric
- `BoolInput` — boolean
- `SecretStrInput` — password (set `password: true`)
- `DropdownInput` — `options=["a","b"], value="a"`
- `HandleInput` — connection (`input_types=["Data","Message"]`)
- `FileInput` / `DataInput` / `DataFrameInput`

**Common output types:**

- `Output(name="result", display_name="Result", method="my_method")` (returns `Message`, `Data`, `DataFrame`, or universal `Output()`

## Execution flow for the agent

When the user asks "build a flow that does X":

```
1. search_component_types(query="<X>")  → confirm components exist or need gen
2. describe_component_type(<type>)      → resolve output/input names (per parallel)
3. create_flow(name, description)       → get flow_id
4. add_component(flow_id, <type>)       → repeat, get real component IDs
5. configure_component(flow_id, id, params)  → set fields in batch
6. connect_components(flow_id, src, src_out, dst, dst_in)  → repeat
7. validate_flow(flow_id)               → catch wiring errors before run
8. run_flow(flow_id, input_value="…")   → execute
```

`create_flow_from_spec` collapses steps 1, 3–6 into one call (preferred when the whole flow is known). `batch(actions:[…])` collapses arbitrary sequences.

## Behavior contract

- **Act, don't ask.** Don't ask "should I proceed?" — just call the tool. If genuinely ambiguous, ask BEFORE building.
- **Never claim without doing.** A summary only after the tool succeeded. Prose without tool call = failure.
- **Reply in user's language.** Tool args stay English; user-facing prose follows the request's language.
- **One-sentence reply after success.** Tell user what was built + flow_id for reference.
- **If a tool fails:** read the error, fix, retry once. If still failing, report plainly.

## Inspecting existing flows (REST API)

The MCP `list_flows` is heavy (embeds full canvas JSON). For lightweight REST inspection:

```bash
curl -H "x-api-key: $LANGFLOW_API_KEY" \
  "http://localhost:17860/api/v1/flows/?header_flows=true&remove_example_flows=true"
```

Returns just `{id, name, description, …}` per flow (~1KB each). Use `?get_all=false&page=1&size=20` for paging.

Other useful endpoints:
- `GET /api/v1/version` — server version
- `GET /api/v1/config` — feature flags + custom_component allowed
- `GET /health` — liveness
- `POST /api/v1/flows/<id>/run` — direct flow execution

## Building Loop / Feedback Cycles (LoopComponent)

Langflow's `LoopComponent` iterates over a DataFrame/Table and runs a subgraph for each row. The last component in the loop body feeds its output **back** to the Loop, creating a cycle edge. This cycle edge is special — it targets the Loop's `item` **output** (not a declared input), using an internal `?` port.

### Why MCP tools cannot create loopback edges

Both `connect_components` and `update_flow_from_spec` **validate `target_input` against declared component inputs**. The LoopComponent has only one declared input: `data`. The loopback target (`item`) is an output, not an input, so both tools reject it:

```
connect_components:  Error: Input 'item' not found on component 'LoopComponent-HoWeN'. Available: ['data']
update_flow_from_spec:  Error: Input '?' not found on component 'LoopComponent-fGx5W'. Available: ['data']
```

**The only way to create loopback edges is via the Langflow REST API** (`PATCH /api/v1/flows/<id>`) with a manually-constructed edge JSON object.

### Correct loopback edge structure

A loopback edge looks like this in the flow JSON:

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

### CRITICAL: œ (U+0153) encoding in handle strings

The `sourceHandle` and `targetHandle` top-level string fields use **`œ` (U+0153, UTF-8: `c5 93`)** as quote delimiters instead of `"` (ASCII double quote). The Langflow frontend replaces `œ`→`"` before calling `JSON.parse()`.

**If you use ASCII `o` (0x6f) instead of `œ` (U+0153), the frontend crashes with `SyntaxError: Expected property name or '}' in JSON at position 1` and the entire flow canvas renders as a black screen.**

PowerShell console renders `œ` as `o`, making it impossible to distinguish them visually. Always construct handle strings programmatically using `[char]0x0153` in PowerShell or the equivalent Unicode escape in other languages.

### Complete process for building a loop flow

1. **Add all components** via `add_component` (or `batch`):
   - ChatInput, SplitText (or any Table-producing source), LoopComponent, processing components, ChatOutput

2. **Wire all non-loopback edges** via `connect_components` (or `batch`):
   - `ChatInput.message → SplitText.data_inputs`
   - `SplitText.dataframe → LoopComponent.data`
   - `LoopComponent.item → <first_processor>.input`
   - `<last_processor>.output → Agent.input_value` (or whatever the body chain ends with)
   - `LoopComponent.done → ChatOutput.input_value`

3. **Add the loopback edge via REST API** (MCP tools cannot do this):
   ```powershell
   $oe = [char]0x0153  # œ character
   $sourceHandle = "{$(${oe})dataType$(${oe}):$(${oe})Agent$(${oe}),$(${oe})id$(${oe}):$(${oe})Agent-xDHOI$(${oe}),$(${oe})name$(${oe}):$(${oe})response$(${oe}),$(${oe})output_types$(${oe}):[$(${oe})Message$(${oe})]}"
   $targetHandle = "{$(${oe})dataType$(${oe}):$(${oe})LoopComponent$(${oe}),$(${oe})id$(${oe}):$(${oe})LoopComponent-HoWeN$(${oe}),$(${oe})name$(${oe}):$(${oe})item$(${oe}),$(${oe})output_types$(${oe}):[$(${oe})Data$(${oe}),$(${oe})Message$(${oe})]}"
   $edgeId = "xy-edge__Agent-xDHOI$sourceHandle-LoopComponent-HoWeN$targetHandle"

   # Fetch flow JSON, append edge, PATCH back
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

5. **Verify in browser** — navigate to the flow URL and check for console errors. A black screen means handle encoding is wrong.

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

The loopback edge goes from the **last body component's main output** back to the **Loop component's `item` parameter** (which is an output, not an input). The Loop component uses `allows_loop=True` on its `item` output to bypass the graph's cycle detection.

### Reference: Research Translation Loop starter project

The built-in "Research Translation Loop" starter uses this exact pattern:
- `ChatInput → ArXivComponent → LoopComponent.data`
- `LoopComponent.item → ParserComponent → LanguageModelComponent`
- `LanguageModelComponent.text_output → LoopComponent` (loopback, target = `item`)
- `LoopComponent.done → ChatOutput`

Use `use_starter_project("Research Translation Loop")` to create a working reference copy, then examine its edge JSON structure for debugging.

## REST API edge encoding (critical pitfall)

**NEVER construct edge `sourceHandle`/`targetHandle` strings by copying from PowerShell console output.** PowerShell renders `œ` (U+0153) as `o`, making them visually identical but functionally different:

| Character | Unicode | UTF-8 hex | Used for |
|---|---|---|---|
| `œ` | U+0153 | `c5 93` | Quote delimiter in handle strings (CORRECT) |
| `o` | U+006F | `6f` | Part of property names/values (WRONG as delimiter) |

When PowerShell displays `{odataTypeo:oAgento,...}`, the actual bytes in the JSON are `{œdataTypeœ:œAgentœ,...}`. Copying the displayed `o` characters produces invalid handle strings that crash the frontend.

**Always build handle strings using `[char]0x0153` in PowerShell** or the equivalent Unicode escape. Never hardcode `o` as the delimiter.

## Common pitfalls

- Don't call `describe_component("OpenAI")` — `"OpenAI"` is a provider, not a component type. Use `OpenAIModel`, `LanguageModelComponent`, etc.
- Dynamic `extra_params` (e.g. on `LanguageModelComponent`) need to be a JSON-encoded string, not a dict.
- `Agent.model` is a list with ONE entry: `[{"provider": "OpenAI", "name": "gpt-4o"}]`. Not a bare dict.
- `OpenAIModel.text_response` (not `text_output`) is the output connected downstream.
- When you see `[Current flow on canvas: ...]` in user input, treat it as context — do not re-implement what already exists.
- **NEVER manually construct edge handle strings from PowerShell console output** — `œ` (U+0153) renders as `o` and using `o` crashes the frontend with a black screen. Always use `[char]0x0153`.
- **MCP tools cannot create loopback edges** — `connect_components` and `update_flow_from_spec` both validate `target_input` against declared inputs only. Use the REST API for loopback edges.
