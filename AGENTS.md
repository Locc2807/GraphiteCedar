# AGENTS.md

Four principles in one file that directly address these issues:
Principle 	Addresses
Think Before Coding 	Wrong assumptions, hidden confusion, missing tradeoffs
Simplicity First 	Overcomplication, bloated abstractions
Surgical Changes 	Orthogonal edits, touching code you shouldn't
Goal-Driven Execution 	Leverage through tests-first, verifiable success criteria
The Four Principles in Detail
1. Think Before Coding

Don't assume. Don't hide confusion. Surface tradeoffs.

LLMs often pick an interpretation silently and run with it. This principle forces explicit reasoning:

    State assumptions explicitly — If uncertain, ask rather than guess
    Present multiple interpretations — Don't pick silently when ambiguity exists
    Push back when warranted — If a simpler approach exists, say so
    Stop when confused — Name what's unclear and ask for clarification

2. Simplicity First

Minimum code that solves the problem. Nothing speculative.

Combat the tendency toward overengineering:

    No features beyond what was asked
    No abstractions for single-use code
    No "flexibility" or "configurability" that wasn't requested
    No error handling for impossible scenarios
    If 200 lines could be 50, rewrite it

The test: Would a senior engineer say this is overcomplicated? If yes, simplify.
3. Surgical Changes

Touch only what you must. Clean up only your own mess.

When editing existing code:

    Don't "improve" adjacent code, comments, or formatting
    Don't refactor things that aren't broken
    Match existing style, even if you'd do it differently
    If you notice unrelated dead code, mention it — don't delete it

When your changes create orphans:

    Remove imports/variables/functions that YOUR changes made unused
    Don't remove pre-existing dead code unless asked

The test: Every changed line should trace directly to the user's request.
4. Goal-Driven Execution

Define success criteria. Loop until verified.

Transform imperative tasks into verifiable goals:
Instead of... 	Transform to...
"Add validation" 	"Write tests for invalid inputs, then make them pass"
"Fix the bug" 	"Write a test that reproduces it, then make it pass"
"Refactor X" 	"Ensure tests pass before and after"

For multi-step tasks, state a brief plan:

1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]

Strong success criteria let the LLM loop independently. Weak criteria ("make it work") require constant clarification.

## Source Of Truth
- Treat this repo as the autonomous implementation workspace for the Clinical Graph RAG system; it currently contains specs/contracts and Docker scaffolding, not an implemented app.
- Read first, in order: `IMPLEMENTATION_CONTRACT.md`, `PROJECT_SPEC.md`, `schemas/postgres_schema.sql`, `schemas/neo4j_constraints.cypher`, `schemas/qdrant_collection_schema.json`, `schemas/chunk_contracts.yaml`, `langflow/component_io_contracts.yaml`, `tests/TEST_SPEC.md`, `docker-compose.yml`, `.env.example`.
- Before changing parser, normalization, chunking, persistence, retrieval, Langflow components, FactNode memory, Docker, or schemas, also read the relevant references under `.agents/skills/clinical_graph_rag_agent_skill/references/`.
- If prompts mention `.agent-skills/clinical-graph-rag/SKILL.md`, use the actual repo path `.agents/skills/clinical_graph_rag_agent_skill/SKILL.md` instead.

## Architecture Rules
- Everytime you are doing works on related to langflow, refer to `langflow-docs` folder for the latest documentation and instructions and follow the instructions there as they are hiarachically categorized and well structured.
- In the spec it suggests all components are placed under the same category but you can organize them as you see fit; just ensure the final structure is intuitive and matches the mental model of the system.
- PostgreSQL is the source of truth for raw JSON, normalized clinical records, full chunk text, patient facts, and ingestion logs; it must be sufficient to rebuild Neo4j and Qdrant.
- Preserve exact clinical ref codes from uploaded JSON: `patient_ref_code`, `examination_ref_code`, `test_ref_code`, `test_item_ref_code`, `image_analyse_ref_code`, `drug_ref_code`, `drug_item_ref_code`.
- Neo4j is only a graph projection for patient timelines, clinical relationships, structured facts, lab observations, imaging, medications, diagnoses, and `FactNode` memory.
- Qdrant is only the hybrid retrieval index; use exactly one collection, `clinical_chunks`.
- Qdrant payload must contain only `tenant_id`, `patient_ref_code`, `chunk_ref_code`, `chunk_type`, `date`, `source_ref_type`, `source_ref_code`, `parent_ref_code`, `examination_ref_code`, `is_abnormal`.
- Never store full raw JSON, full reports, full lab tables, full drug instructions, `text_for_llm`, or `text_for_embedding` in Qdrant payload; fetch full text and structured rows from PostgreSQL by `chunk_ref_code` after retrieval.
- Chunk contracts come from `schemas/chunk_contracts.yaml`; do not flatten whole clinical JSON into arbitrary token chunks.
- `FactNode` memory is personalization context, not clinical evidence; store only explicit durable patient-specific facts and never speculative diagnoses or sensitive inferences.
- Final answers must separate clinical evidence, structured measurements, personalization memory, and model interpretation.

## Implementation Phases
- Phase A is Spec-Test Agent only: write failing tests from the spec and schema before production code; do not implement production code in this phase.
- Phase B is Implementation Agent: implement real code until tests pass; do not delete, skip, weaken, or rewrite tests to fit implementation.
- Use this implementation order unless a task requires a narrower slice: config/env, parser/models, normalizer, abnormal detector, PostgreSQL repositories, Neo4j graph projection, chunk builder, embedding client, Qdrant init/upsert, query router, Neo4j/Qdrant retrievers, PostgreSQL chunk fetcher, reranker, prompt selector/answer synthesizer, FactExtractor/FactNode upserter, Langflow wrappers, Docker init command.
- Langflow custom components must be thin wrappers around importable/tested Python service modules under the application package; do not put business logic inside component classes.

## Query Behavior
- Router output must be strict JSON matching `prompts/router_schema_prompt.md`, not free-form text.
- Use Neo4j/PostgreSQL first for exact numeric values, trends, latest labs, dates, ref codes, medication history, timelines, and memory facts.
- Use Qdrant hybrid retrieval for semantic/narrative evidence, always filtered by `patient_ref_code` when patient context is known.
- Use HyDE only for broad semantic/narrative queries; never use it for exact ref codes, lab names, dates, drug names, or values.
- Reranking input must be PostgreSQL `text_for_llm` fetched by `chunk_ref_code`, and reranking must preserve chunk refs and scores.

## Environment And Runtime
- All endpoints, credentials, image versions, collection names, and model names must come from `.env`/`.env.example`; do not hard-code them in code or Compose.
- OpenAI-compatible LLM and embedding base URLs default to `http://host.docker.internal:20218/v1`; embedding model defaults to `BAAI/bge-m3`.
- Docker Compose services are `api`, `postgres`, `qdrant`, `neo4j`, and `langflow`; containers reach host model services through `host.docker.internal` and Compose `extra_hosts`.
- Documented setup is `docker compose up -d postgres qdrant neo4j`, then `docker compose run --rm api python -m clinical_rag.init_system`, then `docker compose up -d`.
- The init command must be idempotent and create PostgreSQL tables, Neo4j constraints, and Qdrant collection `clinical_chunks`.
- No package manifest or Dockerfile exists yet; add real app/test commands with the implementation rather than guessing them here.

## Testing And Checks
- For ingestion jsons are places under `examinations/` folder.
- Required tests are defined in `tests/TEST_SPEC.md`: parser, normalizer, abnormal detector, chunk builder, Qdrant payload, Neo4j mapper, query router, FactNode extraction, FastAPI endpoints, Docker integration, and Langflow component contracts.
- Mocking is allowed only at external network boundaries in unit tests; never mock clinical parsing, abnormal detection, chunk generation, PostgreSQL schema, Neo4j graph mapping, Qdrant payload, or Langflow I/O contracts.
- Use small real fixture JSON matching `schemas/clinical_json_schema.json`; do not generate fake clinical data to pass tests.
- Useful current spec check: `python .agents/skills/clinical_graph_rag_agent_skill/scripts/validate_spec_structure.py .`.
- `check_no_mock_data.py` is intended for production-code scans but currently flags its own pattern list; fix or exclude the script before treating `python .agents/skills/clinical_graph_rag_agent_skill/scripts/check_no_mock_data.py .` as a required gate.

## Autonomous Workflow
- After each coherent task or phase, inspect `git diff`, run the relevant tests/checks for that slice, stage only intentional changes, commit with a conventional message (`feat:`, `fix:`, `test:`, `refactor:`, `docs:`, `chore:`), then continue autonomously.
- Never commit secrets, `.env`, local volumes, caches, logs, generated junk, or unrelated files.
- If implementation and docs conflict, trust executable contracts/config first, then the schema files, then prose docs.
