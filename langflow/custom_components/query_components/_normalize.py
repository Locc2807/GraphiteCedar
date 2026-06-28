"""Normalization helpers for Langflow query components (private module).

Coerces heterogeneous payload shapes that flow between Langflow components,
the Langflow runtime executor, and the rest of the project:

* ``lfx.schema.Message`` / ``lfx.schema.Data`` (Langflow runtime)
* plain ``dict`` / ``list[dict]`` (programmatic callers)
* ``str`` (raw user input)

Functions:
    normalize_query         -> str
    normalize_candidates    -> list[dict]   dedup by chunk_ref_code
    normalize_evidence      -> list[dict]
    normalize_memory_entries -> list[dict]
    normalize_data_payload  -> dict
"""
from __future__ import annotations

from typing import Any

from lfx.schema import Data, Message


def normalize_query(value: Any) -> str:
    """Extract query text from Message | Data | dict | str | list."""
    if isinstance(value, Message):
        return value.text
    if isinstance(value, list) and value:
        value = value[0]
    if isinstance(value, Data):
        if hasattr(value, "get_text"):
            text = value.get_text()
            if text:
                return text
        return str(value.data.get("text", value.data))
    if isinstance(value, dict):
        return str(value.get("text", value.get("content", "")))
    return str(value)


def normalize_candidates(value: Any) -> list[dict]:
    """Accept Data | dict | list[Data|dict] -> list of candidate dicts (dedup by chunk_ref_code)."""
    if value is None:
        return []
    items = value if isinstance(value, list) else [value]
    merged: dict[str, dict] = {}
    for item in items:
        payload = item.data if isinstance(item, Data) else (item if isinstance(item, dict) else item)
        if not isinstance(payload, dict):
            continue
        for candidate in payload.get("candidates", []):
            if not isinstance(candidate, dict):
                continue
            ref = candidate.get("chunk_ref_code", "")
            if ref and ref not in merged:
                merged[ref] = candidate
    return list(merged.values())


def normalize_evidence(value: Any) -> list[dict]:
    """Accept Data | dict | list[Data|dict] -> list of evidence dicts."""
    if value is None:
        return []
    items = value if isinstance(value, list) else [value]
    merged: list[dict] = []
    for item in items:
        payload = item.data if isinstance(item, Data) else (item if isinstance(item, dict) else item)
        if not isinstance(payload, dict):
            continue
        for ev in payload.get("evidence", []):
            if isinstance(ev, dict):
                merged.append(ev)
    return merged


def normalize_memory_entries(value: Any) -> list[dict]:
    """Accept Data | dict | list[Data|dict] -> list of memory entry dicts."""
    if value is None:
        return []
    items = value if isinstance(value, list) else [value]
    merged: list[dict] = []
    for item in items:
        payload = item.data if isinstance(item, Data) else (item if isinstance(item, dict) else item)
        if not isinstance(payload, dict):
            continue
        for entry in payload.get("memory", payload.get("entries", payload.get("active_memories", []))):
            if isinstance(entry, dict):
                merged.append(entry)
    return merged


def normalize_data_payload(value: Any) -> dict:
    """Coerce Data | dict | list[Data|dict] into a single dict payload."""
    if value is None:
        return {}
    if isinstance(value, list):
        if not value:
            return {}
        first = value[0]
        payload = first.data if isinstance(first, Data) else (first if isinstance(first, dict) else first)
        if isinstance(payload, dict):
            return payload
        return {}
    payload = value.data if isinstance(value, Data) else (value if isinstance(value, dict) else value)
    if isinstance(payload, dict):
        return payload
    return {}
