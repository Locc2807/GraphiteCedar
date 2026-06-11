# Architecture Reference

## Storage roles

PostgreSQL:

- raw JSON
- normalized clinical tables
- chunk full text
- patient facts
- ingestion logs

Neo4j:

- Patient -> Encounter timeline
- Encounter -> labs, imaging, medications, diagnoses
- Patient -> FactNode personalization memory

Qdrant:

- collection `clinical_chunks`
- dense/sparse vectors
- minimal payload only
- no source-of-truth text

Langflow:

- orchestration UI
- custom component wrappers
- not a source-of-truth

FastAPI:

- upload endpoint
- query endpoint
- ingestion status endpoint
- service API for Langflow components if needed

## Docker services

Required services:

- api
- postgres
- qdrant
- neo4j
- langflow

All URLs, credentials, collection names, and model names must come from `.env`.

## Initialization

The system must provide an init command that creates:

- PostgreSQL tables
- Neo4j constraints
- Qdrant collection `clinical_chunks`

The init command must be idempotent.
