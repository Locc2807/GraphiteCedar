---
name: langflow-component-developer
description: "Use this skill when designing Langflow flows, data models, or custom components; debugging input/output mismatches; or deciding whether to reuse an existing Langflow component instead of writing new code."
compatibility: "Designed for current Langflow (lfx-based APIs). Prefer current source/docs and do not rely on legacy import paths unless inspecting old code for reference."
---

# Langflow Component Developer

## When to activate

Use this skill whenever the task involves any of the following:

- designing a Langflow flow from a required sequence of components;
- creating or fixing a custom Langflow component;
- matching input/output ports and data types;
- converting between `Message`, `JSON`, `Table`, `LanguageModel`, `Embeddings`, `Memory`, and `Tool`;
- deciding whether an existing Langflow component already solves the problem.

## Non-negotiable working rules

1. **Reuse first, custom code second.** Before writing a custom component, search Langflow docs and source for an existing component, helper, or bundle that already does the job. If an equivalent component exists, prefer using it or composing it from existing parts.
2. **Modern API only.** For new code, prefer the current `lfx`-based APIs:
   - `from lfx.custom.custom_component.component import Component`
   - `from lfx.io import ...`
   - `from lfx.schema.data import JSON`
   - `from lfx.schema.message import Message`
   Treat `langflow.*` imports as reference material for legacy code, not as the default target for new implementations.
3. **Model the data first.** Define the exact data contract between nodes before writing code.
4. **Do not return plain dicts or strings when a structured type is required.** Wrap structured results in Langflow schema objects.
5. **Do not assume one output type fits all.** Match each output method to the downstream port type explicitly.
6. **Do not write backward-compatibility code unless the user explicitly asks for it.** Optimize for current Langflow.

## Core input/output principles

- `inputs` define what the component receives; `outputs` define what the component can emit.
- `Input.name` becomes the runtime attribute: `self.<name>`.
- `Output.method` is the function Langflow calls to produce that output port.
- `Output.name` is the port identifier, not the return type.
- The real output type is the object returned by the method (`Message`, `JSON`, `Table`, `DataFrame`, etc.).
- Prefer explicit type annotations on output methods.
- Do not rely on raw `dict`, `list`, or `str` when the downstream port expects a Langflow schema object.
- Keep input names semantically stable and short; they are part of the component contract.
- Use `input_types` / port type constraints to make wiring strict and predictable.

## What to inspect first in Langflow

When deciding whether to reuse or extend existing behavior, inspect these core sources and docs first:

- `https://github.com/langflow-ai/langflow/blob/main/src/backend/base/langflow/schema/data.py`
- `https://github.com/langflow-ai/langflow/blob/main/src/backend/base/langflow/schema/message.py`
- `https://github.com/langflow-ai/langflow/blob/main/src/backend/base/langflow/schema/content_types.py`
- Langflow docs:
  - Data types
  - Components overview
  - Create custom Python components
  - Chat Input and Output
  - Structured Output
  - JSON Operations
  - Table Operations
  - Parser
  - Split Text
  - Dynamic Create Data

These are the canonical places that define the runtime data model, port behavior, and current conventions.

## Langflow data model: what each type means

### 1) `Message`
Use `Message` for conversational or prompt-driven text that travels through chat-style components.

Key properties commonly used in practice:

- `text`
- `sender`
- `sender_name`
- `session_id`
- `flow_id`
- `timestamp`
- `files`
- `content_blocks`
- `category`

Important rules:

- `Chat Input` constructs the `Message` object itself. Do not expect upstream callers to send a fully formed `Message` unless the component explicitly supports that.
- Many components accept a `Message`-compatible object, not necessarily every field.
- `Message` is the correct type for chat flows, prompt flows, and many LLM response paths.

### 2) `JSON`
Use `JSON` for structured key/value payloads.

Key properties:

- `.data` holds the structured object.
- `text_key` identifies the primary text field.
- `default_value` provides fallback text when the primary key is missing.

Important rule:

- `JSON` is the modern base type. `Data` exists as a compatibility alias, but new code should prefer `JSON`.

### 3) `Table`
Use `Table` for row/column data and multi-record payloads.

Typical use cases:

- CSV-like tabular data;
- search results;
- structured extraction with multiple rows;
- vector/search result lists;
- data that needs filtering, sorting, or schema changes.

### 4) `LanguageModel`
Use `LanguageModel` when another component needs the model object itself, not the model’s generated text.

### 5) `Embeddings`
Use `Embeddings` only for vector embedding inputs/outputs.

### 6) `Memory`
Use `Memory` for chat-history / external-memory integration.

### 7) `Tool`
Use `Tool` for agent tool integration.

### 8) Unknown / multiple types
If a port supports multiple types, Langflow renders it as a gray port. Inspect the port tooltip or component docs before wiring it.

## How to design a flow with a fixed component order

When the user gives an order such as `A -> B -> C`, design from right to left:

1. Start from the sink.
   - Determine the exact input type the final component expects.
   - Example: `Chat Output` prefers `Message`, `JSON`, or `Table`, then normalizes to `Message`.
2. Define the output type of the previous node to match that sink exactly.
3. Repeat upstream.
4. Only insert conversion components when the types are genuinely incompatible.

### Practical design rule

Prefer this sequence:

- identify the downstream consumer;
- derive its accepted type;
- shape the upstream output to that type;
- avoid conversion nodes unless they are necessary.

### Example: canonical chat flow

`Chat Input (Message)` -> `Prompt Template (Message)` -> `Language Model (Message or LanguageModel, depending on output selection)` -> `Chat Output (Message/JSON/Table -> normalized to Message)`

### Example: structured extraction flow

`Chat Input (Message)` -> `Structured Output (JSON or Table)` -> `Parser (Message)` -> `Chat Output`

### Example: API payload flow

`Webhook/API (JSON)` -> `JSON Operations (JSON)` -> `Parser or Type Convert` -> downstream component expecting `Message`

### Example: tabular flow

`API Request / Search / Split Text (Table or list-like structured output)` -> `Table Operations (Table)` -> `Chat Output` or another table-aware component

## Reuse patterns to prefer before custom code

Before writing a custom component, check whether one of these already covers the use case:

- `Chat Input`
- `Chat Output`
- `Prompt Template`
- `Language Model`
- `Type Convert`
- `Structured Output`
- `JSON Operations`
- `Table Operations`
- `Parser`
- `Split Text`
- `Dynamic Create Data`
- `Message History`
- existing provider bundles

Do not rebuild these behaviors unless the task is genuinely custom.

## Component packaging and folder layout

- Each component file should contain only **one main component class**.
- Related components should live together under the same package/folder.
- Organize components by domain/category, not by incidental implementation details.
- Use the `LANGFLOW_COMPONENTS_PATH` as the root and keep paths stable.

### Recommended layout

If `LANGFLOW_COMPONENTS_PATH = abc/xyz`, then structure components like this:

```text
abc/xyz/category1/a.py
abc/xyz/category1/b.py
abc/xyz/category2/c.py
abc/xyz/category2/d.py
```

### Layout rules

- One file = one primary component class.
- Shared helpers may exist, but keep them minimal and colocated only when they are tightly coupled.
- Do not spread a single component across multiple files unless there is a strong reason.
- Do not create duplicate components that only differ by minor copied code; factor out the shared logic instead.

## Custom component rules

Only write a custom component when the logic is not already covered by Langflow.

### Required shape

- inherit from `Component`
- define **one main class** per component file
- define `inputs` as a class-level list
- define `outputs` as a class-level list
- annotate return types on output methods
- set `group_outputs` correctly
- return schema objects, not raw Python containers, when the port type expects a Langflow data type

### Output grouping

If the component should expose all outputs simultaneously, use `group_outputs=True`.

If the component should let the user select only one output, keep `group_outputs=False` or omit it.

### Type annotation rules

Annotate each output method with the intended return type:

- `-> Message`
- `-> JSON`
- `-> Table`
- `-> DataFrame`
- or a primitive only when absolutely appropriate

Typed annotations are not decoration; they drive visual validation and port coloring.

### Modern skeleton

```python
from lfx.custom.custom_component.component import Component
from lfx.io import StrInput, DataInput, Output
from lfx.schema.data import JSON
from lfx.schema.message import Message

class ModernComponent(Component):
    display_name = "Modern Component"
    description = "Does a focused, non-generic Langflow task."
    icon = "code"
    group_outputs = True

    inputs = [
        StrInput(name="title", display_name="Title", required=True),
        DataInput(name="payload", display_name="Payload", required=True),
    ]

    outputs = [
        Output(display_name="Structured JSON", name="structured_json", method="build_json"),
        Output(display_name="Chat Message", name="chat_message", method="build_message"),
    ]

    def build_json(self) -> JSON:
        return JSON(data={"title": self.title, "payload": self.payload.data})

    def build_message(self) -> Message:
        return Message(text=f"Title: {self.title}", sender="System")
```

## Data type matching checklist

Before connecting two nodes, verify:

- upstream output type matches downstream input type;
- downstream component accepts that type directly;
- the output method returns the correct Langflow schema object;
- lists are used only when the receiver expects lists;
- conversion components are added only when types cannot connect directly.

### Common compatibility rules

- `Chat Input` -> `Message`
- `Prompt Template` -> `Message`
- `Language Model` default output -> `Message`
- `Structured Output` -> `JSON` or `Table`
- `JSON Operations` -> `JSON`
- `Table Operations` -> `Table`
- `Parser` -> `Message`
- `Split Text` -> chunk/list-like structured output or `Table`, depending on mode

## Failure modes to watch for

These are the patterns that most often break Langflow flows:

- returning a plain dict where the port expects `JSON`;
- returning a plain string where the port expects `Message`;
- wiring `JSON` directly into a `Message`-only input without a conversion step;
- using the wrong output grouping mode for multi-output components;
- expecting a `Message` input to accept a fully constructed external chat object when the component itself builds the message;
- assuming `Data` is the primary modern type instead of `JSON`;
- assuming a component with multiple outputs will show every port unless `group_outputs=True`;
- assuming a list of payloads is interchangeable with a single payload.

## Before coding a custom component, do this every time

1. Search for an existing Langflow component that already solves the problem.
2. Inspect the source for the relevant schema and port types.
3. Check whether the problem is actually a type-mismatch that can be solved by re-wiring.
4. Only then write custom code.
5. Keep the component narrow and specific. Do not duplicate core Langflow behavior.

## Decision principle

If Langflow already has the behavior, use Langflow’s code or component graph.
If Langflow has the behavior but exposes it through a different type, add the smallest conversion layer possible.
Only implement new code for the true delta.

## What this skill is not

This skill is not a generic Python style guide.
This skill is not a prompt-engineering manual.
This skill is not a place to reimplement core Langflow components.
This skill exists to make Langflow workflows type-correct, reusable, and easy to maintain.
