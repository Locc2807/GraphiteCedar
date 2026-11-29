"""Ingestion orchestration: parse -> normalize -> chunk -> embed -> persist.

Coordinates PostgreSQL (source of truth), Neo4j (patient graph), Qdrant
(vector store), and entity detection (knowledge registry). Chunks live in
Qdrant only — PostgreSQL holds the raw artifact, the normalized bundle, and
the ingestion run history. Non-critical steps (Neo4j, Qdrant, entity
detection) log warnings on failure instead of aborting, so the PostgreSQL
source of truth is always preserved.
"""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

from .chunks import build_chunks
from .entity_detector import detect_entities
from .neo4j_mapper import build_graph_projection
from parsing.normalizer import normalize_bundle
from parsing.parser import parse_clinical_json

logger = logging.getLogger(__name__)


class IngestionService:
    """Orchestrates the full clinical file ingestion pipeline."""

    def __init__(
        self,
        postgres,
        embedder,
        qdrant,
        neo4j,
        llm=None,
        *,
        tenant_id: str = "default",
    ):
        self.postgres = postgres
        self.embedder = embedder
        self.qdrant = qdrant
        self.neo4j = neo4j
        self.llm = llm
        self.tenant_id = tenant_id

    def ingest_file(
        self, file_bytes: bytes, filename: str, *, legacy: bool | None = None
    ) -> dict[str, Any]:
        """Ingest a single clinical JSON file end-to-end.

        Steps:
          1. parse_clinical_json
          2. normalize_bundle
          3. upsert raw_artifact + normalized_bundle to PostgreSQL
          4. build graph projection -> upsert to Neo4j
          5. embed chunks -> upsert to Qdrant (chunks live in Qdrant only)
          6. detect entities -> upsert to knowledge_registry
          7. return result dict with counters
        """
        content_sha = hashlib.sha256(file_bytes).hexdigest()
        file_ref_code = f"FILE:{content_sha[:16]}"
        ingestion_run_ref_code = f"INGEST:{content_sha[:16]}"
        patient_ref_code: str | None = None
        parsed = None
        warnings: list[str] = []

        try:
            # 1. Parse
            parsed = parse_clinical_json(file_bytes, filename, legacy=legacy)
            patient_ref_code = (
                parsed.examinations[0].patient_ref_code
                if parsed.examinations
                else None
            )

            # 3a. Save raw artifact + create ingestion run
            self.postgres.save_raw_file(
                file_ref_code,
                filename,
                self.tenant_id,
                patient_ref_code,
                content_sha,
                parsed.raw_json,
            )
            self.postgres.create_ingestion_run(
                ingestion_run_ref_code, file_ref_code, status="processing"
            )

            # 2. Normalize
            bundle = normalize_bundle(parsed)

            # 3b. Upsert normalized bundle to PostgreSQL
            self.postgres.upsert_normalized_bundle(bundle, file_ref_code)
            chunks = build_chunks(bundle)

            # 4. Build graph projection -> Neo4j (non-fatal)
            graph = build_graph_projection(bundle)
            try:
                self.neo4j.upsert_patient_graph(
                    graph.nodes, graph.relationships
                )
            except Exception as exc:
                warnings.append(f"neo4j: {exc}")
                logger.warning("Neo4j upsert failed for %s: %s", filename, exc)

            # 5. Embed chunks -> Qdrant (non-fatal)
            qdrant_upserts = 0
            if chunks:
                try:
                    embeddings = self.embedder.embed_texts(
                        [chunk.text for chunk in chunks],
                    )
                    self.qdrant.ensure_collection(len(embeddings[0]))
                    self.qdrant.upsert_chunks(chunks, embeddings)
                    qdrant_upserts = len(chunks)
                except Exception as exc:
                    warnings.append(f"qdrant: {exc}")
                    logger.warning(
                        "Qdrant upsert failed for %s: %s", filename, exc
                    )

            # 6. Detect entities -> knowledge registry (non-fatal)
            entity_count = 0
            try:
                mentions = detect_entities(bundle)
                self.postgres.upsert_entity_mentions(mentions)
                entity_count = len(mentions)
            except Exception as exc:
                warnings.append(f"entities: {exc}")
                logger.warning(
                    "Entity detection failed for %s: %s", filename, exc
                )

            # 7. Build counters + mark succeeded
            counters = {
                "examinations": len(bundle.examinations),
                "lab_panels": len(bundle.lab_panels),
                "lab_items": len(bundle.lab_items),
                "image_reports": len(bundle.image_reports),
                "prescriptions": len(bundle.prescriptions),
                "drug_items": len(bundle.drug_items),
                "chunks": len(chunks),
                "qdrant_upserts": qdrant_upserts,
                "neo4j_nodes": len(graph.nodes),
                "neo4j_relationships": len(graph.relationships),
                "entities": entity_count,
                "warnings": warnings,
            }
            self.postgres.update_ingestion_run(
                ingestion_run_ref_code, status="succeeded", counters=counters
            )
            return {
                "file_ref_code": file_ref_code,
                "ingestion_run_ref_code": ingestion_run_ref_code,
                "patient_ref_code": patient_ref_code,
                "status": "succeeded",
                "counters": counters,
            }

        except Exception as exc:
            logger.exception("Ingestion failed for %s", filename)
            # Ensure a raw artifact + run exist even if parsing failed early
            if parsed is None:
                try:
                    self.postgres.save_raw_file(
                        file_ref_code,
                        filename,
                        self.tenant_id,
                        None,
                        content_sha,
                        [],
                    )
                    self.postgres.create_ingestion_run(
                        ingestion_run_ref_code, file_ref_code, status="processing"
                    )
                except Exception as inner:
                    logger.warning(
                        "Could not record failed run for %s: %s", filename, inner
                    )
            try:
                self.postgres.update_ingestion_run(
                    ingestion_run_ref_code,
                    status="failed",
                    error_message=str(exc),
                    counters={},
                )
            except Exception as inner:
                logger.warning(
                    "Could not update failed run for %s: %s", filename, inner
                )
            return {
                "file_ref_code": file_ref_code,
                "ingestion_run_ref_code": ingestion_run_ref_code,
                "patient_ref_code": patient_ref_code,
                "status": "failed",
                "error": str(exc),
            }

    def ingest_directory(
        self, directory: str | Path, *, legacy: bool | None = None
    ) -> list[dict[str, Any]]:
        """Ingest every *.json file in a directory, sorted by name."""
        path = Path(directory)
        runs: list[dict[str, Any]] = []
        for file_path in sorted(path.glob("*.json")):
            try:
                runs.append(
                    self.ingest_file(
                        file_path.read_bytes(), file_path.name, legacy=legacy
                    )
                )
            except Exception as exc:
                runs.append(
                    {
                        "file": file_path.name,
                        "status": "failed",
                        "error": str(exc),
                    }
                )
        return runs
