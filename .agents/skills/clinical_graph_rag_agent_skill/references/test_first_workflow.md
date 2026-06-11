# Test-First Workflow Reference

## Mandatory two-agent process

First agent: Spec-Test Agent.
Second agent: Implementation Agent.

The Spec-Test Agent creates tests first and must not implement production code.
The Implementation Agent implements code to pass those tests and must not weaken tests.

## Required test categories

- parser unit tests
- normalizer unit tests
- abnormal detector unit tests
- chunk builder unit tests
- Qdrant payload unit tests
- Neo4j graph mapper unit tests
- query router unit tests
- FactNode extraction tests
- FastAPI endpoint tests
- Docker integration tests
- Langflow custom component import/contract tests

## Anti-patterns

Do not test only that a method was called.
Do not make tests pass by mocking parser/chunk output.
Do not replace real data contracts with arbitrary fixtures.
Do not skip integration tests for database side effects.
