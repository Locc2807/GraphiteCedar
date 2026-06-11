# Implementation Contract

This file defines non-negotiable implementation rules for coding agents.

## 1. Two-agent workflow is mandatory

Use two distinct implementation phases:

### Phase A: Spec-Test Agent

The first agent must read the spec and create tests before any implementation code is written.

The Spec-Test Agent must:

1. Read all files in this spec package.
2. Create unit tests, integration tests, and component contract tests.
3. Use small real fixture JSON files derived from the provided schema, not random mock payloads.
4. Test negative cases: missing fields, empty strings, malformed values, qualitative lab results, abnormal detection edge cases, duplicate ingestion.
5. Fail initially because implementation is absent.

The Spec-Test Agent must not implement production code.

### Phase B: Implementation Agent

The second agent must implement code until the tests pass.

The Implementation Agent must:

1. Use the tests as acceptance criteria.
2. Implement the real parser, normalizer, chunk builder, database writers, Qdrant upserter, Neo4j upserter, and Langflow components.
3. Not weaken or delete tests to pass.
4. Not replace production logic with fixtures or mocks.

## 2. No mock-data substitution

Mocking is allowed only for external network boundaries in unit tests.

Mocking is forbidden for:

- clinical JSON parsing
- abnormal detection logic
- chunk generation logic
- PostgreSQL schema contract
- Neo4j graph contract
- Qdrant payload contract
- Langflow component input/output contract

## 3. Component contract rule

Every component must specify:

- input type
- output type
- side effects
- exact responsibility
- forbidden responsibilities
- error behavior

A component must not silently do extra work outside its contract.

## 4. Idempotency rule

Ingestion must be idempotent.

Same file content + same patient + same examination must not create duplicate records.
Use stable ref codes and content hashes.

## 5. Source-of-truth rule

Do not query Qdrant as a source of full clinical truth.
Use Qdrant only to find `chunk_ref_code` candidates. Fetch complete chunk text and structured fields from PostgreSQL.

## 6. Environment rule

All runtime endpoints, credentials, collection names, model names, and Docker image versions must be configurable through `.env`.
Do not hard-code host URLs or passwords in code.

## 7. Langflow custom component rule

Langflow components must be thin wrappers around reusable service modules.
The business logic must be importable and testable outside Langflow.

Bad:

```text
all parsing code inside Langflow component class
```

Good:

```text
langflow component calls clinical_rag.ingestion.parser.parse_json_file(...)
```

## 8. Failure behavior

Failed ingestion must write a failed `ingestion_runs` status with error details.
Partial writes must be detectable.
Re-running an ingestion run must be safe.

## 9. Observability minimum

Log the following counters per ingestion run:

- number of files
- number of encounters
- number of lab panels
- number of lab items
- number of imaging reports
- number of prescriptions
- number of drug items
- number of chunks generated
- number of abnormal observations
- Qdrant upsert count
- Neo4j upsert count
