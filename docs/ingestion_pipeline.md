# Ingestion Pipeline

## Input

FastAPI receives `.json` files through:

```http
POST /api/v1/clinical-files/upload
Content-Type: multipart/form-data
```

The file must be stored in `raw_clinical_files` before parsing side effects are considered complete.

## Stages

1. Save raw file.
2. Parse flexible JSON.
3. Normalize values.
4. Detect abnormal lab values.
5. Upsert PostgreSQL normalized tables.
6. Upsert Neo4j graph projection.
7. Build clinical chunks.
8. Store chunks in PostgreSQL.
9. Embed `text_for_embedding` using BGE-M3 endpoint.
10. Upsert Qdrant `clinical_chunks` with minimal payload.
11. Mark ingestion run as succeeded or failed.

## Idempotency

Stable IDs must be based on source ref codes and content hashes.

Example chunk id:

```text
CHK:{patient_ref_code}:{chunk_type}:{source_ref_code}:{sha256_12}
```

## Abnormal detection

Support these normal range patterns at minimum:

- `3.9 - 6.4`
- `< 2.3`
- `> 80%`
- `ÂM TÍNH`
- `DƯƠNG TÍNH` compared to `ÂM TÍNH`
- sex-specific ranges may be stored raw if sex is unknown

Never guess abnormality when the normal range cannot be parsed.
