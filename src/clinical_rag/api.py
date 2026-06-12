from __future__ import annotations

import hashlib

from fastapi import FastAPI, File, UploadFile

from .chunks import build_chunks
from .normalizer import normalize_bundle
from .parser import parse_clinical_json
from .prompting import synthesize_answer_sections
from .router import route_query


app = FastAPI(title="Clinical Graph RAG API")
_INGESTION_RUNS: dict[str, dict] = {}


@app.post("/api/v1/clinical-files/upload", status_code=202)
async def upload_clinical_file(file: UploadFile = File(...), tenant_id: str = "default") -> dict:
    content = await file.read()
    file_hash = hashlib.sha256(content).hexdigest()
    file_ref_code = f"FILE:{file_hash[:16]}"
    run_ref = f"INGEST:{file_hash[:16]}"
    try:
        parsed = parse_clinical_json(content, file.filename or "upload.json")
        bundle = normalize_bundle(parsed)
        chunks = build_chunks(bundle)
        status = "succeeded"
        patient_ref_code = bundle.patient_ref_code
        counters = {"encounters": len(bundle.examinations), "chunks": len(chunks)}
        error_message = None
    except Exception as exc:
        status = "failed"
        patient_ref_code = None
        counters = {}
        error_message = str(exc)
    _INGESTION_RUNS[run_ref] = {"ingestion_run_ref_code": run_ref, "file_ref_code": file_ref_code, "status": status, "patient_ref_code": patient_ref_code, "counters": counters, "error_message": error_message}
    return {"file_ref_code": file_ref_code, "ingestion_run_ref_code": run_ref, "patient_ref_code": patient_ref_code, "status": status}


@app.get("/api/v1/ingestion-runs/{ingestion_run_ref_code}")
def ingestion_status(ingestion_run_ref_code: str) -> dict:
    return _INGESTION_RUNS.get(ingestion_run_ref_code, {"ingestion_run_ref_code": ingestion_run_ref_code, "status": "unknown"})


@app.post("/api/v1/chat/query")
def chat_query(payload: dict) -> dict:
    route = route_query(payload["query"], payload.get("patient_ref_code"))
    answer = synthesize_answer_sections([], [], [], "Retrieval services are ready to supply evidence for this route.")
    return {"answer": answer, "route_plan": route.__dict__, "evidence": []}
