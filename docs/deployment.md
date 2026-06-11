# Deployment and Initialization

## Initial setup

1. Copy `.env.example` to `.env`.
2. Start infrastructure:

```bash
docker compose up -d postgres qdrant neo4j
```

3. Run initialization:

```bash
docker compose run --rm api python -m clinical_rag.init_system
```

The init command must:

- create PostgreSQL tables if missing
- create Neo4j constraints if missing
- create Qdrant collection `clinical_chunks` if missing
- verify LLM endpoint health if configured
- verify embedding endpoint health if configured

4. Start all services:

```bash
docker compose up -d
```

## Environment rule

Never hard-code endpoints in code. Use `.env`.

## Localhost caveat

Inside Docker containers, `host.docker.internal` is used to reach a model server on the host machine. On Linux, compose may need `extra_hosts` mapping.
