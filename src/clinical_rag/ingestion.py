from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from .chunks import build_chunks
from .neo4j_mapper import build_graph_projection
from .normalizer import normalize_bundle
from .parser import parse_clinical_json


class IngestionService:
    def __init__(
        self, postgres, embedder, qdrant, neo4j, *, tenant_id: str = "default"
    ):
        self.postgres = postgres
        self.embedder = embedder
        self.qdrant = qdrant
        self.neo4j = neo4j
        self.tenant_id = tenant_id

    def ingest_file(self, file_bytes: bytes, filename: str) -> dict[str, Any]:
        content_sha = hashlib.sha256(file_bytes).hexdigest()
        file_ref_code = f"FILE:{content_sha[:16]}"
        ingestion_run_ref_code = f"INGEST:{content_sha[:16]}"
        parsed = None
        try:
            parsed = parse_clinical_json(file_bytes, filename)
            patient_ref_code = (
                parsed.examinations[0].patient_ref_code if parsed.examinations else None
            )
            self.postgres.save_raw_file(
                file_ref_code=file_ref_code,
                filename=filename,
                tenant_id=self.tenant_id,
                patient_ref_code=patient_ref_code,
                content_sha256=content_sha,
                raw_json=parsed.raw_json,
            )
            self.postgres.create_ingestion_run(
                ingestion_run_ref_code, file_ref_code, status="processing"
            )
            bundle = normalize_bundle(parsed)
            self.postgres.upsert_normalized_bundle(bundle, file_ref_code)
            graph = build_graph_projection(bundle)
            self.neo4j.upsert_graph(graph)
            chunks = build_chunks(bundle)
            self.postgres.upsert_chunks(chunks)
            embeddings = self.embedder.embed_texts(
                [chunk.text_for_embedding for chunk in chunks]
            )
            if chunks:
                self.qdrant.ensure_collection(len(embeddings[0]))
                self.qdrant.upsert_chunks(chunks, embeddings)
            counters = {
                "encounters": len(bundle.examinations),
                "lab_panels": len(bundle.lab_panels),
                "lab_items": len(bundle.lab_items),
                "image_reports": len(bundle.image_reports),
                "prescriptions": len(bundle.prescriptions),
                "drug_items": len(bundle.drug_items),
                "chunks": len(chunks),
                "qdrant_upserts": len(chunks),
                "neo4j_nodes": len(graph.nodes),
                "neo4j_relationships": len(graph.relationships),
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
            if parsed is None:
                self.postgres.save_raw_file(
                    file_ref_code=file_ref_code,
                    filename=filename,
                    tenant_id=self.tenant_id,
                    patient_ref_code=None,
                    content_sha256=content_sha,
                    raw_json=[],
                )
                self.postgres.create_ingestion_run(
                    ingestion_run_ref_code, file_ref_code, status="processing"
                )
            self.postgres.update_ingestion_run(
                ingestion_run_ref_code,
                status="failed",
                error_message=str(exc),
                counters={},
            )
            return {
                "file_ref_code": file_ref_code,
                "ingestion_run_ref_code": ingestion_run_ref_code,
                "patient_ref_code": patient_ref_code if parsed else None,
                "status": "failed",
                "error": str(exc),
            }

    def ingest_directory(self, directory: str | Path) -> list[dict[str, Any]]:
        path = Path(directory)
        runs = []
        for file_path in sorted(path.glob("*.json")):
            try:
                runs.append(self.ingest_file(file_path.read_bytes(), file_path.name))
            except Exception as exc:
                runs.append({
                    "file": file_path.name,
                    "status": "failed",
                    "error": str(exc),
                })
        return runs
