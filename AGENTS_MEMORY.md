# AGENTS_MEMORY — GraphiteCedar

### 2026-10-26 — RAG query flow restored (Langflow + local embeddings + Ollama on GPU host)

**Topology (SSH host `192.168.14.45`, user `ha`)**
- Real project path: `/home/ha/Desktop/project/medihome/chatbot/GraphiteCedar` (zsh shows it shortened as `~/De/p/medihome/ch/GraphiteCedar`; do not scp into the shortened path).
- Query flow name `RAG chat Clinical`, flow id `a512c653-8d04-49f8-8a20-bd3fd39bebd1`.

**Embeddings: Infinity container, not vLLM**
- The embedding gateway on port `20218` is a Docker container named `infinity-embeddings` (`michaelf34/infinity:latest`), run as `-p 20218:7997 --model-id BAAI/bge-m3 --port 7997 --device cpu --url-prefix /v1`.
- After `docker start infinity-embeddings` the service needs ~80s to warm up (model load) before the port accepts connections — during that window connections are refused. Log line to wait for: `Application startup complete` / `Uvicorn running on http://0.0.0.0:7997`.
- `docker update --restart unless-stopped infinity-embeddings` so it survives restarts.
- `.env` `EMBEDDING_BASE_URL=http://host.docker.internal:20218/v1`, `EMBEDDING_MODEL=BAAI/bge-m3`, `EMBEDDING_DIMENSION=1024` — matches the 256 points already in Qdrant.

**GOTCHA: Langflow "vLLM Embeddings" node cannot talk to Infinity**
- That node wraps `langchain_openai.OpenAIEmbeddings` with default `check_embedding_ctx_length=True`, so it tokenizes text and POSTs **token-id arrays**. Infinity requires `input` to be a string → `HTTP 422`:
  `string_type ... loc=['body','text','input','list[constrained-str]',0] ... input=[51, 51080, ...]`, surfacing as `Error building Component Qdrant Search`.
- Setting `model_kwargs` cannot fix it: the component passes it into the `OpenAIEmbeddings(...)` **call/create payload**, not the constructor.
- Fix used: replace the node with the built-in **Ollama Embeddings** node (`langchain_ollama`, hits native `/api/embed` with raw text): base URL `http://host.docker.internal:11434`, model `bge-m3`. Ollama's `bge-m3` is 1024-dim, matching the ingested vectors.

**LLM: Ollama on GTX 1660 (6 GB VRAM)**
- `ollama ps` on this box: `qwen2.5:14b` = 10.0 GB → `59%/41% CPU/GPU`, **6.2 tok/s**; `qwen2.5:7b` = 5.2 GB → `21%/79% CPU/GPU`, **24.8 tok/s**.
- 14b does not fit 6 GB VRAM (gnome-shell already holds ~800 MB) so most layers fall back to CPU. Use `qwen2.5:7b` in the flow.
- `ollama ps` reports `CONTEXT 4096` by default → long RAG prompts can be silently truncated; raise `num_ctx` in the Ollama node if answers lose context.

**Langflow client timeout is hardcoded**
- `src/app/api.py` ~L217: `LangflowClient(..., timeout=300.0)`. A slow flow surfaces as `{"detail":"Langflow unreachable: timed out"}`. The `api` service has no `src` bind mount, so changing it needs `docker compose up -d --build api`.

**Verified working**
- `POST /api/v1/chat/query {"patient_ref_code":"DR180001474","query":"Tóm tắt tình trạng bệnh gan"}` returned a grounded Vietnamese answer citing examination ref codes in ~2m29s.

**Shell gotcha**
- Commands copied from chat can arrive with backticks wrapped around URLs (`'`http://…`'`); zsh then runs command substitution. Strip the backticks before running.

### 2026-10-28 — Local checkout has a parent repository without HEAD
- In this Windows checkout, `git rev-parse --show-toplevel` returns `F:/4.Cty Vega`, not the GraphiteCedar project directory; `git status --short -- .` reports the project as untracked (`?? ./`).
- Read-only exploration agents with `isolation: worktree` failed: `Failed to resolve base branch "HEAD"` / `git rev-parse returned no commit for HEAD`.
- Use direct read-only file tools for source exploration when worktree creation is unavailable. Do not stage the parent directory or unrelated files; an initial parent-repository commit requires an explicit decision about repository boundaries.

### 2026-10-28 — Source reading: executable storage and chat contracts override README
- `src/ingestion/service.py` persists raw artifacts and normalized records to PostgreSQL; clinical chunk text is sent to Qdrant. `src/config/qdrant_payload.py:build_qdrant_payload` includes the `text` field, and `langflow/custom_components/query_components/hybrid_qdrant_search.py` reads that text directly from search payloads.
- README claims Qdrant stores minimal metadata and PostgreSQL supplies chunk text; those claims do not describe the current implementation.
- `src/app/routes/chat.py` always requires `LANGFLOW_CHAT_FLOW_ID` and invokes Langflow; no Python-direct chat fallback is implemented there. Upload supports Langflow or Python-direct ingestion; directory ingestion uses the Python service.
- `AGENTS.md` still says no manifest/Dockerfile exists, but `pyproject.toml` and `Dockerfile` are present. README also names specification files absent from this local file listing. Follow executable source/config first.

### 2026-10-28 — Test collection blocked by missing local Langflow runtime
- `python -m pytest --collect-only -q -p no:cacheprovider` exited 2: 5 tests collected, 9 collection errors, all reporting `ModuleNotFoundError: No module named 'lfx'`.
- This is a local dependency blocker, not evidence that component tests pass or that deployed flows work. No packages were installed and no live services were called during source reading.
- Static inspection of `langflow/custom_components/memory/memory_retrieval.py` shows `HandleInput` and `DataFrame` referenced without imports; class definition needs `HandleInput`, and the empty-analysis branch needs `DataFrame`.
- `tests/langflow_components/test_query_analyzer.py:test_analyze_returns_structured_data` expects `user_intent`, but the current `QueryAnalysis` model and component output omit that field; the assertion is out of sync with source.

### 2026-10-28 — Continued source reading and limited test verification
- `python -m pytest tests/langflow_components/test_slm_enforcement.py -q -p no:cacheprovider` passed: 2 tests. These instantiate `QueryAnalysis` with preselected values; they do not exercise LLM output or validate a deployed flow.
- New-format adapter (`src/parsing/adapter.py`) intentionally maps `pulse` to canonical blood pressure and incoming `blood_pressure` to heart rate; child imaging/test references are remapped to the parent's examination code.
- Python-direct `IngestionService` builds only the patient graph. Langflow `Neo4jGraphBuilder` also builds the knowledge projection; do not assume the two ingestion paths produce identical graph data.
- Ingestion preserves PostgreSQL records when Neo4j/vector/entity steps fail, returning `status=succeeded` with `counters.warnings`; inspect warnings and `qdrant_upserts`, not status alone.
- Qdrant ingestion writes named vector `text_dense`; `QdrantSearch.vector_name` defaults to empty. Wiring/config must explicitly select the same named vector for this collection.
- Langflow `SQLRetrieverComponent.retrieve` mutates analysis and forces `retrieval_plan.sql=True`. Core SQL execution does not use its `patient_ref_code` argument to enforce a patient filter; Qdrant adds no patient filter when scope is empty. Patient scope is not an authorization boundary.
- `SafetyValidatorToolComponent.validate` deliberately returns the original answer when the validator LLM fails (fail-open). Whether this component actually gates chat output depends on saved flow wiring, which was not inspected.
- Source reading did not modify application source or call live services; only this memory file was updated. Git diff does not show the project's untracked files, and no commit was created in the parent repository.

### 2026-10-28 — Remaining component contracts and syntax check
- Parsed all 58 Python files under `src` and `langflow/custom_components` with `ast.parse` in an isolated Python process: syntax passed. This does not check imports or runtime names.
- `MemoryManager.extract_and_store` returns `list[dict]`, but `MemoryExtractionToolComponent.run` serializes each stored item as `f.__dict__`; any non-empty successful extraction reaches an `AttributeError` on a dict (static source finding, live flow not run).
- `KnowledgeFetcherComponent.lookup` emits one flat result without `entity_key`; `KnowledgeGraphBuilder._enrich` expects `data['results']` containing rows keyed by `entity_key`. A direct connection does not supply ontology enrichment without a reshaping step.
- Langflow `DocumentWriter.write` serializes the normalized bundle as `raw_json`, then `PostgresRepository.save_raw_file` serializes that string again. This differs from Python-direct ingestion's canonical parsed-record JSON and stores a JSON string rather than the original artifact object/list.
- `/ready` returns JSON `status=not_ready` without setting a failing HTTP status and only probes PostgreSQL for ingestion readiness, not the embedding endpoint.
- `git diff --check` produced no tracked-diff errors; project and memory remain untracked in the parent repository. No initial commit or source fixes were made.

### 2026-11-09 — Server→local sync after Fix A (query_analyzer + api timeout)
- Pulled server `src/retrieval/query_analyzer.py` via `cat` and rewrote the LOCAL copy to match verbatim: 356 lines, syntax OK (`ast.parse`), `_SYSTEM_PROMPT` block sha256 = `d0a7e9c270897c11b5c828d97fd7805f5d02b55b982d24bea69f3d059f2d4b8c` (equals server).
- Prompt-hash reproduction (PowerShell): read file `-Encoding UTF8`, take lines from `^_SYSTEM_PROMPT = """` through the first `^"""$`, join with LF + trailing LF, sha256 over UTF8 bytes — matches the server `awk … | sha256sum`.
- GOTCHA: the server file has NO blank line after the module docstring and after `logger = logging.getLogger(__name__)` (the head was rewritten by the fix script). Reproduce exactly, otherwise the line count drifts from the verified 356.
- `src/app/api.py` LOCAL synced: `timeout=300.0` → `timeout=900.0` (L218, `LangflowClient`).
- `src/retrieval/sql_retriever.py` LOCAL is STALE: 114 lines, contains NO `LIMIT` at all, whereas the server has the lab-history fallback query with `LIMIT 500`. A one-line patch is impossible — needs the server file content or a git clone.
- Local git: repo root is `F:/4.Cty Vega`, `No commits yet on master`, NO remote; GraphiteCedar source is untracked there → cannot `git pull`/commit locally without first initializing a proper repo inside the project.

### 2026-11-29 — Pushed working copy to personal GitHub (Locc2807/GraphiteCedar)
- The local project dir was NOT a git repo (git root was parent `F:/4.Cty Vega`, no commits). Ran `git init -b main` INSIDE `f:\4.Cty Vega\3.Du_an\GraphiteCedar\GraphiteCedar` → nested repo; the project's git root is now the project dir itself.
- Target `https://github.com/Locc2807/GraphiteCedar.git` existed but was EMPTY. Pushed branch `main`, single initial commit `5426d8e` (109 files). Verified via `git ls-remote origin`.
- Excluded sensitive/artifact files via an appended `.gitignore` block: patient sample `DR180001474.json`, `flow_current.json`, `flow_current.backup.json`, `flow_payload.json`, `RAG chat .json`, `/examinations/`. `flow_current.json` embeds many api_key/secret tokens → never commit unsanitized.
- Local working copy DIVERGES from team repo `NexusFlow-Lab/GraphiteCedar` (HEAD `0359434`): 34 common files differ (mostly formatting + some logic), 7 files only-local (`src/parsing/adapter.py`, `AGENTS_MEMORY.md`, flow JSONs), 4 files only-in-clone (`local_embeddings.py`, `local_llm.py`, `src/ingestion/sparse_enrich.py`, `tests/perf/flagembedding_bench.py`). Local `prompts/base_prompt.md` is OLDER than team `0359434`.
- Decision: push the local working copy as-is (self-consistent — local `api.py` uses `settings.embedding_input_type` and local `config.py` defines it). Team git history was NOT imported into the new repo.
- Push auth: global git identity `vudacloc` / `vudacloc2k5@gmail.com`; push succeeded via credential helper. Set `$env:GIT_TERMINAL_PROMPT=0` to avoid an interactive hang.





