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


## Dependency Resolution Priority
When integrating external services (vector stores, LLMs, embedders, databases), resolve in this order:
1. **Langflow built-in component** — highest priority, use within Langflow flows/custom components
2. **Langchain** — for Python code outside Langflow, prefer langchain integrations
3. **Python SDK/library** — official client library (e.g., `openai`, `qdrant-client`)
4. **Write custom from scratch** — last resort, only when nothing above fits

## Environment And Runtime
- All endpoints, credentials, image versions, collection names, and model names must come from `.env`/`.env.example`; do not hard-code them in code or Compose.
- OpenAI-compatible LLM and embedding base URLs default to `http://host.docker.internal:20128/v1`; embedding model defaults to `BAAI/bge-m3`.
- Docker Compose services are `api`, `postgres`, `qdrant`, `neo4j`, and `langflow`; containers reach host model services through `host.docker.internal` and Compose `extra_hosts`.
- Documented setup is `docker compose up -d postgres qdrant neo4j`, then `docker compose run --rm api python -m clinical_rag.init_system`, then `docker compose up -d`.
- The init command must be idempotent and create PostgreSQL tables, Neo4j constraints, and Qdrant collection `clinical_chunks`.
- No package manifest or Dockerfile exists yet; add real app/test commands with the implementation rather than guessing them here.


## Autonomous Workflow
- After each coherent task or phase, inspect `git diff`, run the relevant tests/checks for that slice, stage only intentional changes, commit with a conventional message (`feat:`, `fix:`, `test:`, `refactor:`, `docs:`, `chore:`), then continue autonomously.
- Never commit secrets, `.env`, local volumes, caches, logs, generated junk, or unrelated files.
- If implementation and docs conflict, trust executable contracts/config first, then the schema files, then prose docs.
