"""Normalization helpers for Langflow custom components and retrieval pipeline.

These helpers coerce the heterogeneous payload shapes that flow between Langflow
components, the Langflow runtime executor, and the rest of the project:

* `lfx.schema.Message` / `lfx.schema.Data` (Langflow runtime)
* plain `dict` / `list[dict]` (programmatic callers)
* `str` (raw user input)

Functions:
    normalize_query         -> str
    normalize_candidates    -> list[dict]   dedup by chunk_ref_code
    normalize_evidence      -> list[dict]
    normalize_memory_entries -> list[dict]
    normalize_data_payload  -> dict

The lazy `lfx` import keeps this module usable outside Langflow
(e.g. tests, ingestion scripts) where `lfx` is not installed.
"""
from __future__ import annotations

from typing import Any


def _maybe_lfx_classes() -> tuple[type | None, type | None]:
    """Best-effort import of Langflow schemas. Returns (Message, Data) or (None, None)."""
    try:  # pragma: no cover - exercised only inside Langflow runtime
        from lfx.schema import Data as _Data
        from lfx.schema import Message as _Message
        return _Message, _Data
    except Exception:
        return None, None


def _as_dict(value: Any) -> Any:
    """Return the underlying dict for Data/dict; passthrough otherwise."""
    Message, Data = _maybe_lfx_classes()
    if Data is not None and isinstance(value, Data):
        return value.data
    if isinstance(value, dict):
        return value
    return value


def normalize_query(value: Any) -> str:
    """Extract query text from Message | Data | dict | str | list."""
    Message, Data = _maybe_lfx_classes()
    if Message is not None and isinstance(value, Message):
        return value.text
    if isinstance(value, list) and value:
        value = value[0]
    if Data is not None and isinstance(value, Data):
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
        payload = _as_dict(item)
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
        payload = _as_dict(item)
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
        payload = _as_dict(item)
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
        payload = _as_dict(first)
        if isinstance(payload, dict):
            return payload
        return {}
    payload = _as_dict(value)
    if isinstance(payload, dict):
        return payload
    return {}
