# Langflow Custom Components Contract

Custom components must be Python classes loaded from `LANGFLOW_COMPONENTS_PATH`.
Each component must be a thin wrapper around tested service code.

A component may import from `clinical_rag.*`, but the core business logic must not depend on Langflow runtime.

## Required component groups

Ingestion:

- ClinicalJsonParser
- PostgresRawFileWriter
- ClinicalNormalizer
- AbnormalLabDetector
- PostgresClinicalUpserter
- Neo4jClinicalGraphUpserter
- ClinicalChunkBuilder
- BgeM3Embedder
- QdrantClinicalChunksUpserter

Query:

- PatientResolver
- ClinicalQueryRouter
- Neo4jClinicalRetriever
- QdrantHybridRetriever
- HyDEGenerator
- PostgresChunkFetcher
- NvidiaRerankComponent
- PromptSelector
- AnswerSynthesizer

Memory:

- FactExtractor
- FactNodeUpserter

## Important rule

Do not build a component that takes arbitrary JSON and secretly performs all ingestion steps.
Small, single-purpose components are easier to debug in Langflow and easier to test outside Langflow.
