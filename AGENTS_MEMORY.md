# Agent Memory

Persistent notes from prior sessions. Future agents MUST read this before starting work and append new findings as they happen.

---

### 2026-06-24 — Langflow MCP login

- `langflow_login(username, password)` fails with HTTP 401 / "user not found" against existing Langflow instances even when the configured `LANGFLOW_API_KEY` env var is valid.
- **Correct auth path**: the `langflow-server` MCP server picks up `LANGFLOW_API_KEY` from the environment automatically (per `opencode.json` MCP config that runs `uvx --from lfx lfx-mcp`). Skip `langflow_login` when an API key is configured; subsequent `langflow_*` tool calls authenticate transparently via the env var.
- Only fall back to `langflow_login` when no API key is set or it has been rotated.

### 2026-06-25 — Ephemeral tests

- Unit tests written for custom ingest components (`tests/unit/test_clinical_ingest_components.py`) are strictly ephemeral.
- **Gitignore policy**: `tests/` directory must be ignored in `.gitignore` and never committed to git history to prevent polluting the codebase with temporary test rigs.
- Run tests by copying them into the Langflow/API container as needed: `docker cp tests/unit/... <container>:/app/tests/unit/` and running `pytest`.
