"""Ingestion orchestration: parse -> normalize -> chunk -> embed -> persist.

Coordinates PostgreSQL (source of truth), Neo4j (patient graph), Qdrant
(vector store), and entity detection (knowledge registry). Chunks live in
Qdrant only — PostgreSQL holds the raw artifact, the normalized bundle, and
the ingestion run history.

Failure model
-------------
PostgreSQL is written first and is the source of truth, so a failure in the
secondary steps (Neo4j, Qdrant, entity detection) never aborts the run. It is
not hidden either: the run is marked ``partial`` and records which steps
failed (``counters["failed_steps"]``) and why (``error_message``). Only
``succeeded`` means every projection is in place. Because the raw file is kept
in PostgreSQL and every secondary step is an idempotent upsert, a ``partial``
(or ``failed``) run can be repaired with :meth:`IngestionService.reconcile_run`.
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

from .chunks import build_chunks
from .entity_detector import detect_entities
from .neo4j_mapper import build_graph_projection
from parsing.normalizer import normalize_bundle
from parsing.parser import parse_clinical_json

logger = logging.getLogger(__name__)

STATUS_PROCESSING = "processing"
STATUS_SUCCEEDED = "succeeded"
STATUS_PARTIAL = "partial"
STATUS_FAILED = "failed"
RUN_STATUSES = (STATUS_PROCESSING, STATUS_SUCCEEDED, STATUS_PARTIAL, STATUS_FAILED)
RECONCILABLE_STATUSES = (STATUS_PARTIAL, STATUS_FAILED)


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

    # ------------------------------------------------------------------
    # Ingest
    # ------------------------------------------------------------------

    def ingest_file(self, file_bytes: bytes, filename: str) -> dict[str, Any]:
        """Ingest a single clinical JSON file end-to-end.

        Steps:
          1. parse_clinical_json
          2. save raw artifact + create the ingestion run (PostgreSQL)
          3. normalize_bundle + upsert it (PostgreSQL)
          4. project to Neo4j, embed -> Qdrant, detect entities (secondary)
          5. mark the run ``succeeded`` / ``partial`` and return its counters
        """
        content_sha = hashlib.sha256(file_bytes).hexdigest()
        file_ref_code = f"FILE:{content_sha[:16]}"
        ingestion_run_ref_code = f"INGEST:{content_sha[:16]}"
        patient_ref_code: str | None = None
        parsed = None

        try:
            parsed = parse_clinical_json(file_bytes, filename)
            patient_ref_code = (
                parsed.examinations[0].patient_ref_code
                if parsed.examinations
                else None
            )

            self.postgres.save_raw_file(
                file_ref_code,
                filename,
                self.tenant_id,
                patient_ref_code,
                content_sha,
                parsed.raw_json,
            )
            self.postgres.create_ingestion_run(
                ingestion_run_ref_code, file_ref_code, status=STATUS_PROCESSING
            )

            bundle = normalize_bundle(parsed)
            self.postgres.upsert_normalized_bundle(bundle, file_ref_code)

            return self._finish_run(
                bundle,
                filename=filename,
                file_ref_code=file_ref_code,
                ingestion_run_ref_code=ingestion_run_ref_code,
                patient_ref_code=patient_ref_code,
            )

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
                        ingestion_run_ref_code,
                        file_ref_code,
                        status=STATUS_PROCESSING,
                    )
                except Exception as inner:
                    logger.warning(
                        "Could not record failed run for %s: %s", filename, inner
                    )
            return self._record_failure(
                file_ref_code, ingestion_run_ref_code, patient_ref_code, exc
            )

    def ingest_directory(self, directory: str | Path) -> list[dict[str, Any]]:
        """Ingest every *.json file in a directory, sorted by name."""
        path = Path(directory)
        runs: list[dict[str, Any]] = []
        for file_path in sorted(path.glob("*.json")):
            try:
                runs.append(self.ingest_file(file_path.read_bytes(), file_path.name))
            except Exception as exc:
                runs.append(
                    {
                        "file": file_path.name,
                        "status": STATUS_FAILED,
                        "error": str(exc),
                    }
                )
        return runs

    # ------------------------------------------------------------------
    # Reconcile (retry)
    # ------------------------------------------------------------------

    def reconcile_run(self, ingestion_run_ref_code: str) -> dict[str, Any]:
        """Re-run a ``partial`` or ``failed`` run from the stored raw artifact.

        Rebuilds the bundle from ``raw_artifacts`` and repeats every step with
        idempotent upserts (PostgreSQL rows, Neo4j MERGE, deterministic Qdrant
        point ids), so it is safe to call repeatedly.

        Raises ``LookupError`` if the run or its artifact is missing and
        ``ValueError`` if the run is not in a reconcilable state.
        """
        run = self.postgres.get_ingestion_run(ingestion_run_ref_code)
        if run is None:
            raise LookupError(f"ingestion run not found: {ingestion_run_ref_code}")

        status = run["status"]
        file_ref_code = run["file_ref_code"]
        if status == STATUS_SUCCEEDED:
            return {
                "ingestion_run_ref_code": ingestion_run_ref_code,
                "file_ref_code": file_ref_code,
                "status": STATUS_SUCCEEDED,
                "reconciled": False,
            }
        if status not in RECONCILABLE_STATUSES:
            raise ValueError(
                f"run {ingestion_run_ref_code} is '{status}'; "
                f"only {', '.join(RECONCILABLE_STATUSES)} runs can be reconciled"
            )

        artifact = self.postgres.get_raw_artifact(file_ref_code)
        if artifact is None:
            raise LookupError(f"raw artifact not found: {file_ref_code}")

        filename = artifact.get("filename") or "reconcile.json"
        patient_ref_code = artifact.get("patient_ref_code")
        try:
            parsed = parse_clinical_json(
                json.dumps(artifact["raw_json"], ensure_ascii=False).encode("utf-8"),
                filename,
            )
            if not parsed.examinations:
                raise ValueError("stored artifact has no examinations to reconcile")
            patient_ref_code = parsed.examinations[0].patient_ref_code
            bundle = normalize_bundle(parsed)
            self.postgres.upsert_normalized_bundle(bundle, file_ref_code)
            result = self._finish_run(
                bundle,
                filename=filename,
                file_ref_code=file_ref_code,
                ingestion_run_ref_code=ingestion_run_ref_code,
                patient_ref_code=patient_ref_code,
            )
        except Exception as exc:
            logger.exception("Reconcile failed for %s", ingestion_run_ref_code)
            result = self._record_failure(
                file_ref_code, ingestion_run_ref_code, patient_ref_code, exc
            )
        result["reconciled"] = True
        return result

    def reconcile_pending(
        self,
        statuses: tuple[str, ...] = RECONCILABLE_STATUSES,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Reconcile every run currently in ``statuses`` (oldest first is not guaranteed)."""
        results: list[dict[str, Any]] = []
        for run in self.postgres.list_ingestion_runs(statuses=statuses, limit=limit):
            try:
                results.append(self.reconcile_run(run["ingestion_run_ref_code"]))
            except Exception as exc:  # one bad run must not stop the sweep
                results.append(
                    {
                        "ingestion_run_ref_code": run["ingestion_run_ref_code"],
                        "status": run["status"],
                        "error": str(exc),
                    }
                )
        return results

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _finish_run(
        self,
        bundle,
        *,
        filename: str,
        file_ref_code: str,
        ingestion_run_ref_code: str,
        patient_ref_code: str | None,
    ) -> dict[str, Any]:
        """Run the secondary steps, then mark the run succeeded or partial."""
        chunks = build_chunks(bundle, tenant_id=self.tenant_id)
        graph = build_graph_projection(bundle)
        failures: dict[str, str] = {}

        # Neo4j patient graph
        try:
            self.neo4j.upsert_patient_graph(graph.nodes, graph.relationships)
        except Exception as exc:
            failures["neo4j"] = str(exc)
            logger.warning("Neo4j upsert failed for %s: %s", filename, exc)

        # Embed chunks -> Qdrant
        qdrant_upserts = 0
        if chunks:
            try:
                embeddings = self.embedder.embed_texts([chunk.text for chunk in chunks])
                self.qdrant.ensure_collection(len(embeddings[0]))
                self.qdrant.upsert_chunks(chunks, embeddings)
                qdrant_upserts = len(chunks)
            except Exception as exc:
                failures["qdrant"] = str(exc)
                logger.warning("Qdrant upsert failed for %s: %s", filename, exc)

        # Entity detection -> knowledge registry
        entity_count = 0
        try:
            mentions = detect_entities(bundle)
            self.postgres.upsert_entity_mentions(mentions)
            entity_count = len(mentions)
        except Exception as exc:
            failures["entities"] = str(exc)
            logger.warning("Entity detection failed for %s: %s", filename, exc)

        warnings = [f"{step}: {message}" for step, message in failures.items()]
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
            "failed_steps": sorted(failures),
            "warnings": warnings,
        }
        status = STATUS_PARTIAL if failures else STATUS_SUCCEEDED
        self.postgres.update_ingestion_run(
            ingestion_run_ref_code,
            status=status,
            error_message="; ".join(warnings) or None,
            counters=counters,
        )
        return {
            "file_ref_code": file_ref_code,
            "ingestion_run_ref_code": ingestion_run_ref_code,
            "patient_ref_code": patient_ref_code,
            "status": status,
            "failed_steps": counters["failed_steps"],
            "counters": counters,
        }

    def _record_failure(
        self,
        file_ref_code: str,
        ingestion_run_ref_code: str,
        patient_ref_code: str | None,
        exc: Exception,
    ) -> dict[str, Any]:
        try:
            self.postgres.update_ingestion_run(
                ingestion_run_ref_code,
                status=STATUS_FAILED,
                error_message=str(exc),
                counters={},
            )
        except Exception as inner:
            logger.warning(
                "Could not update failed run for %s: %s", ingestion_run_ref_code, inner
            )
        return {
            "file_ref_code": file_ref_code,
            "ingestion_run_ref_code": ingestion_run_ref_code,
            "patient_ref_code": patient_ref_code,
            "status": STATUS_FAILED,
            "error": str(exc),
        }
