---
name: langflow-component-developer
description: "Use this skill when designing Langflow flows, data models, or custom components; debugging input/output mismatches; or deciding whether to reuse an existing Langflow component instead of writing new code. Also covers integrating external agents with Langflow via the lfx-mcp server."
compatibility: "Designed for current Langflow (lfx-based APIs). Prefer current source/docs and do not rely on legacy import paths unless inspecting old code for reference."
---

# Langflow Component Developer

## Activation Triggers
- Designing flows or custom Langflow components.
- Fixing I/O port type mismatches.
- Structuring `Message`, `JSON`, `Table`, `LanguageModel`, `Embeddings`, `Memory`, `Tool`.
- Integrating external agents via `lfx-mcp`.

## Core Rules
1. **Reuse first**: Search existing components/bundles before writing custom code.
2. **Modern API imports**:
   - `from lfx.custom.custom_component.component import Component`
   - `from lfx.io import ...`
   - `from lfx.schema.data import JSON`
   - `from lfx.schema.message import Message`
   - Avoid legacy `langflow.*` paths for new code.
3. **Data contract first**: Define node types and connections before writing code.
4. **Wrap types**: Do not return plain dict/str when port expects schema object (`Message`, `JSON`).
5. **Thin wrapper pattern**: Keep business logic in service modules (`clinical_rag.*`). Components are raw I/O adapters.

## Core I/O & Types
- `Input.name` becomes instance attribute `self.<name>`.
- `Output.method` is function called by Langflow. Output methods must have explicit return type annotations (`-> Message`, `-> JSON`, `-> Table`).
- **`Message`**: For conversational text. Constructed by `Chat Input` / consumed by `Chat Output`.
- **`JSON`**: Structured payloads. `JSON` is canonical, `Data` is alias. `.data` holds dict. Import from `lfx.schema.data import JSON` (not `lfx.schema`).
- **`Table`**: Tabular row/col data, vector search outputs.
- **`LanguageModel` / `Embeddings` / `Memory` / `Tool`**: Object handles for component injection.

## Canonical Flows
- **Chat**: `Chat Input (Message)` -> `Prompt Template (Message)` -> `Language Model` -> `Chat Output (Message)`
- **Extraction**: `Chat Input` -> `Structured Output (JSON/Table)` -> `Parser (Message)` -> `Chat Output`
- **Tabular**: `Split Text/API (Table)` -> `Table Operations (Table)` -> `Chat Output`

## Folder Layout
- Root: `LANGFLOW_COMPONENTS_PATH` (e.g. `abc/xyz/`).
- Organize by domain: `abc/xyz/category/component_file.py`.
- Rule: **One primary component class per file**. Colocate helper functions minimally.

## Custom Component Skeleton
```python
from lfx.custom.custom_component.component import Component
from lfx.io import StrInput, DataInput, Output
from lfx.schema.data import JSON
from lfx.schema.message import Message

class ModernComponent(Component):
    display_name = "Modern Component"
    description = "Non-generic component example."
    icon = "code"
    group_outputs = True # True = expose all ports simultaneously. False = user-selected port.

    inputs = [
        StrInput(name="title", display_name="Title", info="Title string.", required=True),
        DataInput(name="payload", display_name="Payload", info="JSON input.", required=True),
    ]

    outputs = [
        Output(display_name="Data Out", name="data_out", method="build_data"),
        Output(display_name="Msg Out", name="msg_out", method="build_msg"),
    ]

    def build_data(self) -> JSON:
        inner = self.payload.data if isinstance(self.payload, JSON) else self.payload
        return JSON(data={"title": self.title, "payload": inner})

    def build_msg(self) -> Message:
        return Message(text=f"Title: {self.title}", sender="System")
```

## Input Catalog (`lfx.io`)
- Types: `StrInput`, `MessageTextInput`, `MultilineInput`, `MultilineSecretInput`, `SecretStrInput`, `IntInput`, `FloatInput`, `BoolInput`, `SliderInput`, `DictInput`, `NestedDictInput`, `DropdownInput`, `FileInput`, `CodeInput`, `HandleInput`, `DataInput` (alias for `JSONInput`), `JSONInput` (canonical), `MessageInput`, `TableInput`, `ToolsInput`, `TabInput`.
- Common params: `name`, `display_name`, `info`, `required`, `value`, `advanced` (hide in advanced tab), `refresh_button`.

## Dynamic Config (`update_build_config`)
For updating fields dynamically based on other inputs. Add `refresh_button=True` to trigger.
```python
def update_build_config(self, build_config: dict, field_value: str, field_name: str | None = None) -> dict:
    if field_name == "provider":
        build_config["model_name"]["options"] = ["model_a", "model_b"]
        build_config["model_name"]["value"] = "model_a"
    return build_config
```

## Common Failures
- Returning plain `dict`/`str` instead of schema objects.
- Missing `group_outputs=True` for multi-output nodes.
- Wiring `JSON` into `Message` inputs directly without a parser/converter node.
- Placed logic inside component instead of importable package module.

## External Agent Integration (`lfx-mcp`)
MCP server command: `uvx --from lfx lfx-mcp`. Needs `LANGFLOW_SERVER_URL` and `LANGFLOW_API_KEY`.
- **Key Tools**:
  - `search_component_types(query)`
  - `describe_component_type(component_type)`
  - `create_flow_from_spec(spec)` / `update_flow_from_spec(flow_id, spec)`
  - `run_flow(flow_id, input_value)`
  - `connect_components(flow_id, source_id, source_output, target_id, target_input)`
- **Flow Spec DSL**:
  ```yaml
  name: Simple Flow
  nodes:
    A: ChatInput
    B: OpenAIModel
  edges:
    A.message -> B.input_value
  config:
    B.model_name: gpt-4o
    B.system_message: |
      System text.
  ```
- **Auth**: API key (preferred via environment) or `login(username, password)` (fails 401 if API key exists in server config).
