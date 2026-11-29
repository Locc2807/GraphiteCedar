# Critic Review: KnowledgeFetcher & Graph Implementation Plan

This document provides an adversarial critique of the proposed "Medical Knowledge Graph (MKG) Implementation" plan (`.omo/plans/knowledge-graph-implementation.md`) and establishes a hardened, production-ready architecture.

## 1. Flaws and Limitations (Ranked by Severity)

1. **[CRITICAL] Synchronous Latency & Pipeline Blocking:**
   The original plan implies the KnowledgeFetcher runs as a step in the ingestion flow ("Phase 3: Update Neo4jGraphBuilder to look up standardized entity ID..."). Calling external APIs (UMLS, RxNav) synchronously during the main document ingestion pipeline (`POST /api/v1/files/upload`) will cause severe latency, block database transactions, and lead to HTTP 504 timeouts. The ingestion flow must remain fast and deterministic.

2. **[HIGH] Vietnamese-to-English Ontology Gap:**
   The plan glosses over language barriers: "Map it to a canonical Concept Unique Identifier... by asking the LLM to provide the standard English term and querying the API." UMLS and RxNav search endpoints are heavily optimized for English. Searching for "đau thắt ngực" will fail. Performing an LLM translation *synchronously per entity per document* is massively expensive and slow.

3. **[HIGH] API Rate Limits and Resilience:**
   UMLS UTS API requires authentication and imposes strict rate limits. RxNav limits to 20 requests/second. The plan lacks a batching, caching, or rate-limiting strategy. A burst of patient records with hundreds of unique entities would result in IP bans or 429 Too Many Requests errors.

4. **[MEDIUM] Graph Synchronization Race Conditions:**
   Phase 3 suggests updating the synchronous `Neo4jGraphBuilder` to draw `IS_DRUG` and `HAS_DIAGNOSIS` edges. If the entity hasn't been grounded (fetched) yet, the builder has no CUI/RxCUI to link to. The patient graph builder and the knowledge graph builder operate on fundamentally different timelines and must be decoupled.

5. **[LOW] State Management in PostgreSQL:**
   The `knowledge_registry` table has a `status` column (`detected`, `fetched`, `failed`) and a `neo4j_synced` boolean. The plan fails to define how the KnowledgeFetcher interacts with this state machine to prevent duplicate fetching or track failed API lookups.

---

## 2. API Contract & Research Details

### UMLS (Unified Medical Language System) REST API
*   **Purpose:** Standardizing Diseases, Symptoms, and Lab Markers to CUIs.
*   **Authentication:** Requires an API key (UTS Ticket-Granting Ticket).
*   **Endpoint (Search):** `GET https://uts-ws.nlm.nih.gov/rest/search/current?string={term}&searchType=exact`
*   **Endpoint (Relations):** `GET https://uts-ws.nlm.nih.gov/rest/content/current/CUI/{cui}/relations`
*   **Constraint:** Heavily English-biased. Querying requires a highly accurate English medical term.

### RxNav (National Library of Medicine) REST API
*   **Purpose:** Standardizing Medications to RxCUIs.
*   **Authentication:** None required.
*   **Rate Limit:** 20 requests per second per IP.
*   **Endpoint (Search):** `GET https://rxnav.nlm.nih.gov/REST/approximateTerm.json?term={term}`
*   **Endpoint (Interactions):** `GET https://rxnav.nlm.nih.gov/REST/interaction/interaction.json?rxcui={rxcui}`
*   **Constraint:** Drugs often have local brand names in Vietnam (e.g., "Panadol Extra" vs "Acetaminophen"). The LLM translation step must extract the generic active ingredient before querying.

---

## 3. Caching & Resilience Strategy

To solve the flaws above, the system must implement a **Two-Tier Asynchronous Caching Strategy** centered around the PostgreSQL `knowledge_registry` table.

### The State Machine (`knowledge_registry.status`)
1.  **`detected`**: Inserted by the synchronous ingestion pipeline (ClinicalNER).
2.  **`translating`**: Picked up by the background worker to translate VN -> EN via LLM.
3.  **`fetching`**: Sent to UMLS/RxNav.
4.  **`fetched`**: CUI/RxCUI acquired. Ready for Neo4j sync.
5.  **`failed`**: API error or term not found. Requires manual review or retry backoff.

### Caching Rules
*   **Never translate twice:** Once an entity has an English translation in `metadata->>'english_term'`, cache it permanently.
*   **Never fetch twice:** The `knowledge_registry` maps the SHA256 of the Vietnamese canonical name directly to the CUI/RxCUI (`source_id`). If `status == 'fetched'`, skip external APIs.
*   **Batching:** The background worker must fetch records in batches of 50, passing a list of terms to the LLM for translation to minimize token overhead, and throttling API requests to 5 req/sec.

---

## 4. Revised Concrete Plan (Implementation Ready)

This revised architecture splits the work into a synchronous fast-path (Ingestion) and an asynchronous slow-path (Knowledge Enrichment).

### Step A: Synchronous Ingestion (Fast Path)
1.  **Deprecate `EntityDetector`**: Replace it with `ClinicalNERComponent` using SLM structured output (`EntityExtraction` schema).
2.  **Local DB Upsert Only**: `ClinicalNERComponent` extracts Vietnamese terms (e.g., "đau thắt ngực") and upserts them to `knowledge_registry` with `status = 'detected'`. It **does not** call UMLS/RxNav.
3.  **Patient Graph Isolation**: `Neo4jGraphBuilder` builds ONLY the patient graph (`Patient`, `Examination`, `Medication`). It does NOT attempt to create `IS_DRUG` or `HAS_DIAGNOSIS` edges.

### Step B: Asynchronous Knowledge Fetcher (Slow Path)
Create a standalone Python worker script (`src/ingestion/knowledge_fetcher.py`) designed to run via cron or a background scheduler.
1.  **Poll Database**: Select rows from `knowledge_registry` where `status = 'detected'`.
2.  **LLM Translation Batch**: Group 50 entities. Send a single prompt to the SLM/LLM: "Translate these Vietnamese medical terms to standard English clinical concepts (active ingredients for drugs, SNOMED terms for diseases)." Update `metadata` with the English translations.
3.  **API Grounding**: Iterate the English terms. Call RxNav for drugs. Call UMLS for diseases/symptoms. Update `source_id` with the returned RxCUI/CUI. Set `status = 'fetched'`.

### Step C: Asynchronous Graph Cross-Linking
Within the same worker (or a subsequent cron job):
1.  **Poll Database**: Select rows from `knowledge_registry` where `status = 'fetched'` AND `neo4j_synced = false`.
2.  **Populate Knowledge Nodes**: Use the Neo4j Python client to `MERGE` the standardized `:Drug`, `:Disease`, and `:Symptom` nodes into the graph using their CUI/RxCUI.
3.  **Draw Cross-Links**: Execute Cypher queries to link the patient graph to the newly created knowledge nodes.
    *   *Example:* `MATCH (m:Medication {canonical_drug_name: $vn_name}), (d:Drug {rxcui: $rxcui}) MERGE (m)-[:IS_DRUG]->(d)`
4.  **Mark Synced**: Update PostgreSQL `neo4j_synced = true`.

### Step D: Query Analyzer Prompt Guard
To prevent hallucinations while the background worker is catching up:
1.  Ensure the `QueryAnalyzer` system prompt strictly limits Cypher generation to the known, populated schemas. Do not expose `TREATS`, `INTERACTS_WITH`, or `CAUSES` to the SLM until the Knowledge Fetcher has successfully populated those relationships in Phase 2 of the graph enrichment project.
