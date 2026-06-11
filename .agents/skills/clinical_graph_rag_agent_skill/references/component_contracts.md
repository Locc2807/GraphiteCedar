# Component Contracts Reference

## Component design

Each component must specify input, output, responsibility, forbidden responsibilities, and error behavior.

## Required ingestion components

- ClinicalJsonParser
- PostgresRawFileWriter
- ClinicalNormalizer
- AbnormalLabDetector
- PostgresClinicalUpserter
- Neo4jClinicalGraphUpserter
- ClinicalChunkBuilder
- BgeM3Embedder
- QdrantClinicalChunksUpserter

## Required query components

- PatientResolver
- ClinicalQueryRouter
- Neo4jClinicalRetriever
- QdrantHybridRetriever
- HyDEGenerator
- PostgresChunkFetcher
- ClinicalReranker
- PromptSelector
- AnswerSynthesizer

## Required memory components

- FactExtractor
- FactNodeUpserter

## Thin wrapper rule

Langflow components wrap service modules. They must not contain core business logic that cannot be tested outside Langflow.

## Forbidden component behavior

- Parser must not write databases.
- Normalizer must not call LLM.
- Chunk builder must not call embeddings.
- Qdrant upserter must not store full text payload by default.
- AnswerSynthesizer must not retrieve evidence.
- FactExtractor must not upsert facts.
