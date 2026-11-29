# Langflow Data Types & NVIDIA Reranker Integration Guide

**Document Version:** 1.0  
**Date:** 2026-07-04  
**Langflow Version:** 1.1+ (lfx-based)  
**langchain-nvidia-ai-endpoints:** 1.4.3

---

## Table of Contents

1. [Overview](#overview)
2. [Core Type System](#core-type-system)
3. [Type Conversion Matrix](#type-conversion-matrix)
4. [NVIDIA Reranker Deep Dive](#nvidia-reranker-deep-dive)
5. [Custom Component Integration](#custom-component-integration)
6. [Complete Working Examples](#complete-working-examples)

---

## Overview

Langflow 1.1+ uses the **lfx** package as its type foundation. All data types now live in `lfx.schema`, with `langflow.schema` acting as a compatibility re-export layer.

### Key Changes from Legacy Langflow
- `Data` → **`JSON`** (Data is now an alias)
- `DataFrame` → **`Table`** (DataFrame is now an alias)
- `Message` remains `Message` (enhanced with content blocks)
- All types support cross-module isinstance checks via `CrossModuleModel`

---

## Core Type System

### 1. JSON (formerly Data)

**Location:** `lfx.schema.data.JSON` (aliased as `Data`)

**Purpose:** Generic key-value storage with text extraction helpers.

**Structure:**
```python
from lfx.schema.data import JSON, Data  # Both work

json_obj = JSON(
    data={
        "text": "Main content",
        "metadata": {"key": "value"},
        "custom_field": 123
    },
    text_key="text",      # Which key holds the main text
    default_value=""      # Fallback if text_key missing
)
```

**Key Methods:**
```python
# Text access
text = json_obj.get_text()           # Returns data["text"]
json_obj.set_text("New text")        # Sets data["text"]

# Conversions
doc = json_obj.to_lc_document()      # → langchain Document
msg = json_obj.to_lc_message()       # → langchain BaseMessage
message = json_obj.to_message()      # → Langflow Message
table = json_obj.to_dataframe()      # → Langflow Table

# Filtering
filtered = json_obj.filter_data("$.results[*].name")  # JSONPath

# Attribute-style access
json_obj.my_field = "value"          # Same as data["my_field"]
print(json_obj.my_field)             # Reads from data dict
```

**From LangChain:**
```python
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage

# From Document
doc = Document(page_content="Text", metadata={"key": "val"})
json_obj = JSON.from_document(doc)

# From BaseMessage
msg = HumanMessage(content="Hello")
json_obj = JSON.from_lc_message(msg)
```

---

### 2. Message

**Location:** `lfx.schema.message.Message`

**Purpose:** Chat/conversation messages with sender, attachments, and structured content blocks.

**Structure:**
```python
from lfx.schema.message import Message

msg = Message(
    text="Hello, world!",
    sender="User",                    # "User" or "AI"
    sender_name="John Doe",
    files=["path/to/image.png"],      # Attachments
    session_id="session-123",
    timestamp="2026-07-04 14:30:00.000000 UTC",
    properties={                      # Visual/metadata
        "text_color": "blue",
        "icon": "user"
    },
    content_blocks=[                  # Structured content
        ContentBlock(
            title="Code Output",
            contents=[
                TextContent(text="Result: 42")
            ]
        )
    ]
)
```

**Key Methods:**
```python
# Conversions
lc_msg = msg.to_lc_message()          # → HumanMessage or AIMessage
data = msg.to_data()                  # → JSON/Data
table = msg.to_dataframe()            # → Table (single row)

# From LangChain
msg = Message.from_lc_message(HumanMessage(content="Hi"))

# From template
msg = Message.from_template(
    template="Hello {name}!",
    name="Alice"
)

# Safe ID access (messages only get IDs after DB storage)
if msg.has_id():
    msg_id = msg.require_id()         # Raises if no ID
else:
    msg_id = msg.get_id()             # Returns None if no ID
```

**File Attachments:**
```python
# Images are auto-detected and converted to Image objects
msg = Message(
    text="Check this out",
    files=[
        "image.png",                   # Auto → Image(path="image.png")
        Image(path="photo.jpg"),       # Explicit Image
        "data.txt"                     # Plain file path (text)
    ]
)

# get_file_content_dicts() extracts for LLM vision APIs
content_dicts = msg.get_file_content_dicts(model_name="gpt-4o")
# Returns:
# [
#   {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}},
#   {"type": "text", "text": "File 'data.txt' contents:\n..."}
# ]
```

---

### 3. Table (formerly DataFrame)

**Location:** `lfx.schema.dataframe.Table` (aliased as `DataFrame`)

**Purpose:** Pandas DataFrame subclass for tabular data.

**Structure:**
```python
from lfx.schema.dataframe import Table, DataFrame  # Both work
import pandas as pd

# From list of dicts
table = Table([
    {"name": "Alice", "age": 30},
    {"name": "Bob", "age": 25}
])

# From list of JSON objects
json_list = [JSON(data={"x": 1}), JSON(data={"x": 2})]
table = Table(json_list)

# From pandas DataFrame
df = pd.DataFrame({"col": [1, 2, 3]})
table = Table(data=df)
```

**Key Methods:**
```python
# Conversions
json_list = table.to_data_list()      # → List[JSON]
json_obj = table.to_data()            # → JSON(data={"results": [...]})
docs = table.to_lc_documents()        # → List[Document]
msg = table.to_message()              # → Message (markdown table)

# Row operations
table = table.add_row({"name": "Charlie", "age": 35})
table = table.add_rows([{...}, {...}])

# Smart column ordering (content first, system metadata last)
table = table.smart_column_order()

# All pandas methods work
filtered = table[table["age"] > 25]
grouped = table.groupby("age").mean()
```

**Pandas Integration:**
```python
# Table IS a pandas DataFrame
isinstance(table, pd.DataFrame)  # True

# Use any pandas operation
table["new_col"] = table["age"] * 2
table = table.sort_values("age")
summary = table.describe()
```

---

## Type Conversion Matrix

| From / To | JSON | Message | Table | Document | BaseMessage |
|-----------|------|---------|-------|----------|-------------|
| **JSON** | — | `to_message()` | `to_dataframe()` | `to_lc_document()` | `to_lc_message()` |
| **Message** | `to_data()` | — | `to_dataframe()` | — | `to_lc_message()` |
| **Table** | `to_data()` | `to_message()` | — | `to_lc_documents()` | — |
| **Document** | `JSON.from_document()` | — | — | — | — |
| **BaseMessage** | `JSON.from_lc_message()` | `Message.from_lc_message()` | — | — | — |
