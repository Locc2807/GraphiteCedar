
```mermaid
flowchart TD

    %% ================= INGESTION =================

    subgraph ING["1. INGESTION (Offline)"]
        direction LR

        JSONIN["Validated Clinical JSON"]

        DW["Document Writer"]
        CB["Chunk Builder"]
        PGB["Patient Graph Builder"]

        PGDB[("PostgreSQL")]
        QDDB[("Qdrant")]
        NEODB[("Neo4j")]

        JSONIN --> DW --> PGDB
        JSONIN --> CB --> QDDB
        JSONIN --> PGB --> NEODB
    end

    %% ================= MEDICAL KNOWLEDGE =================

    subgraph MKG["2. Medical Knowledge Graph Enrichment"]
        direction TBlangflow-assistant-investigation\langflow-source\src\lfx\src\lfx\components

        DETECT["Clinical Entity Detector<br/>drugs / diagnoses / labs / symptoms"]

        FETCH["Knowledge Fetcher<br/>lazy enrichment"]

        SOURCES["Knowledge Sources<br/>RxNorm / DrugBank / SNOMED / Guidelines"]

        KGB["Medical Knowledge Builder"]

        DETECT --> FETCH
        FETCH --> SOURCES
        SOURCES --> KGB
        KGB --> NEODB
    end

    PGDB --> DETECT

    %% ================= QUERY =================

    subgraph QRY["3. QUERY FLOW"]
        direction TB

        USERQ["User"]

        QSLM["Query Analysis SLM<br/>intent + rewrite + HYDE + retrieval plan"]

        subgraph RET["Retrieval"]
            direction LR

            SQLR["SQL Retriever"]

            VECR["Vector Retriever"]

            GRAPHR["Graph Retriever"]

        end

        RAW["Raw Candidates"]

        RR["Cross Encoder Reranker"]

        FUSE["Context Fusion"]

        PB["Prompt Builder"]

        AGENT["Agent"]

        MEMTOOL["Memory Manager"]

        MEMDB[("PostgreSQL<br/>memory_profile<br/>memory_clinical")]

        MEMSLM["Memory Extraction SLM"]

        SAFE["Safety Validator SLM"]

        OUT["Response"]

        USERQ --> QSLM

        QSLM --> SQLR
        QSLM --> VECR
        QSLM --> GRAPHR

        SQLR --> RAW
        VECR --> RAW
        GRAPHR --> RAW

        RAW --> RR

        RR --> FUSE

        MEMDB -.-> FUSE

        FUSE --> PB

        PB --> AGENT

        AGENT --> MEMTOOL

        MEMTOOL --> MEMDB

        AGENT --> MEMSLM

        MEMSLM --> MEMDB

        AGENT --> SAFE --> OUT
    end

    PGDB -.-> SQLR
    PGDB -.-> RR

    QDDB -.-> VECR

    NEODB -.-> GRAPHR
```