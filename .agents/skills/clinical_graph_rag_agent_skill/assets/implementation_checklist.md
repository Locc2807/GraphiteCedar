# Implementation Checklist

- [ ] Tests written before implementation.
- [ ] Parser accepts real schema and unknown extra fields.
- [ ] Normalizer preserves raw values.
- [ ] Abnormal detector conservative on unparseable ranges.
- [ ] PostgreSQL stores raw and normalized data.
- [ ] Neo4j constraints created.
- [ ] Qdrant `clinical_chunks` created.
- [ ] Qdrant payload is minimal.
- [ ] Full text fetched from PostgreSQL before reranking.
- [ ] FactNode memory separated from clinical evidence.
- [ ] Langflow components are thin wrappers.
- [ ] Docker Compose uses `.env` for endpoints and credentials.
- [ ] Init command is idempotent.
