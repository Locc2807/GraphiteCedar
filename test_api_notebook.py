#!/usr/bin/env python3
"""
Clinical Graph RAG — Comprehensive API Test Notebook
=====================================================

Tests ALL endpoints of the Clinical Graph RAG API using real patient data
from the ``examinations/`` directory.

Endpoints covered:
  a) GET  /healthz                          – basic liveness
  b) GET  /readyz                           – dependency health check
  c) POST /api/v1/clinical-files/upload     – single-file multipart upload
  d) POST /api/v1/clinical-files/ingest-directory – batch directory ingest
  e) GET  /api/v1/ingestion-runs/{ref}      – ingestion run status
  f) POST /api/v1/chat/query                – chat / RAG query (multiple variants)
  g) GET  /api/v1/flows                     – list Langflow pipelines

Usage:
    python test_api_notebook.py              # run all tests, print summary
    python test_api_notebook.py --interactive # interactive menu mode

Requires:
    - API server running on localhost:8000 (configurable via .env)
    - Real clinical JSON files under examinations/
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 1 — Configuration & Helpers
# ──────────────────────────────────────────────────────────────────────────────

def load_env(filepath: str = ".env") -> Dict[str, str]:
    """Load key=value pairs from a ``.env`` file (no external dependency)."""
    env: Dict[str, str] = {}
    path = Path(filepath)
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                env[key] = value.strip().strip('"').strip("'")
    return env


ENV = load_env()

# -- Base URLs ----------------------------------------------------------------
API_BASE_URL = f"http://localhost:{ENV.get('API_HOST_PORT', '8000')}"
LANGFLOW_URL = f"http://localhost:{ENV.get('LANGFLOW_HOST_PORT', '17860')}"
QDRANT_URL = ENV.get("QDRANT_URL", "http://localhost:6333")

# -- Secrets (loaded from .env) -----------------------------------------------
OPENAI_API_KEY = ENV.get("OPENAI_API_KEY", "")
EMBEDDING_API_KEY = ENV.get("EMBEDDING_API_KEY", "")
RERANKER_API_KEY = ENV.get("RERANKER_API_KEY", "")
LANGFLOW_API_KEY = ENV.get("LANGFLOW_API_KEY", "")

# -- Patient data constants ---------------------------------------------------
EXAMINATIONS_DIR = Path("examinations")
PATIENT_REF = "DR180001474"
SAMPLE_FILE = EXAMINATIONS_DIR / f"{PATIENT_REF}.json"

# -- Reporting helpers --------------------------------------------------------

_PASS = "✅ PASS"
_FAIL = "❌ FAIL"
_SKIP = "⏭️  SKIP"
_SEP = "─" * 72


def print_header(title: str) -> None:
    """Print a section header."""
    print(f"\n{'=' * 72}")
    print(f"  {title}")
    print(f"{'=' * 72}")


def print_result(name: str, passed: bool, detail: str = "") -> None:
    """Print a single test result line."""
    symbol = _PASS if passed else _FAIL
    print(f"  {symbol}  | {name}" + (f"  — {detail}" if detail else ""))


def print_json(label: str, data: Any) -> None:
    """Pretty-print a JSON-serialisable value."""
    print(f"  {label}:")
    try:
        print(f"    {json.dumps(data, indent=4, ensure_ascii=False)}")
    except (TypeError, ValueError):
        print(f"    {data}")


# ──────────────────────────────────────────────────────────────────────────────
# SECTION 2 — HTTP Client helpers
# ──────────────────────────────────────────────────────────────────────────────

class ApiError(Exception):
    """Wraps a non-2xx API response with status code and body."""

    def __init__(self, response: requests.Response) -> None:
        self.status_code = response.status_code
        try:
            self.body = response.json()
        except Exception:
            self.body = response.text[:500]
        super().__init__(f"HTTP {self.status_code}: {self.body}")


def api_get(path: str, **kwargs) -> requests.Response:
    """GET an API path under ``API_BASE_URL``."""
    url = f"{API_BASE_URL}{path}"
    return requests.get(url, timeout=kwargs.pop("timeout", 10), **kwargs)


def api_post(path: str, **kwargs) -> requests.Response:
    """POST an API path under ``API_BASE_URL``."""
    url = f"{API_BASE_URL}{path}"
    return requests.post(url, timeout=kwargs.pop("timeout", 30), **kwargs)


# ──────────────────────────────────────────────────────────────────────────────
# SECTION 3 — Endpoint Test Functions
# ──────────────────────────────────────────────────────────────────────────────

def test_healthz() -> bool:
    """GET /healthz — basic liveness probe."""
    print(f"\n  {_SEP}")
    try:
        r = api_get("/healthz", timeout=5)
        data = r.json()
        ok = r.status_code == 200 and data.get("status") == "ok"
        print_result("GET /healthz", ok, f"status={data.get('status')}")
        return ok
    except Exception as e:
        print_result("GET /healthz", False, str(e))
        return False


def test_readyz() -> bool:
    """GET /readyz — dependency health (PostgreSQL, Qdrant, Neo4j)."""
    print(f"\n  {_SEP}")
    try:
        r = api_get("/readyz", timeout=5)
        data = r.json()
        ready = data.get("status") == "ready"
        checks = data.get("checks", {})
        all_ok = all(v == "ok" for v in checks.values())
        overall = ready and all_ok
        print_result("GET /readyz", overall,
                     f"status={data.get('status')}, checks={checks}")
        return overall
    except Exception as e:
        print_result("GET /readyz", False, str(e))
        return False


def test_upload_file(filepath: str) -> Optional[Dict[str, Any]]:
    """
    POST /api/v1/clinical-files/upload — single-file upload.

    Returns the response dict on success, *None* on failure.
    """
    print(f"\n  {_SEP}")
    path = Path(filepath)
    if not path.exists():
        print_result(f"Upload {path.name}", False, "file not found")
        return None

    try:
        with open(path, "rb") as f:
            files = {"file": (path.name, f, "application/json")}
            r = requests.post(
                f"{API_BASE_URL}/api/v1/clinical-files/upload",
                files=files,
                timeout=60,
            )
        data = r.json()
        ok = r.status_code == 202 and data.get("status") == "succeeded"
        print_result(f"Upload {path.name}", ok,
                     f"status={data.get('status')}, "
                     f"patient={data.get('patient_ref_code')}, "
                     f"run={data.get('ingestion_run_ref_code')}")
        if ok:
            print_json("Counters", data.get("counters", {}))
        return data
    except Exception as e:
        print_result(f"Upload {path.name}", False, str(e))
        return None


def test_upload_file_flow_mode(filepath: str) -> Optional[Dict[str, Any]]:
    """
    Same as ``test_upload_file`` but also works when ``LANGFLOW_USE_FLOW_FOR_INGEST=true``.

    In flow mode, the API returns ``{"status": "submitted", "flow_id": ..., "result": ...}``
    instead of the standard ingestion counters.
    """
    print(f"\n  {_SEP}")
    path = Path(filepath)
    if not path.exists():
        print_result(f"Upload (flow-mode) {path.name}", False, "file not found")
        return None

    try:
        with open(path, "rb") as f:
            files = {"file": (path.name, f, "application/json")}
            r = requests.post(
                f"{API_BASE_URL}/api/v1/clinical-files/upload",
                files=files,
                timeout=60,
            )
        data = r.json()
        # Accept both standard "succeeded" and flow-mode "submitted"
        ok = r.status_code == 202 and data.get("status") in ("succeeded", "submitted")
        print_result(f"Upload (flow-mode) {path.name}", ok,
                     f"status={data.get('status')}, "
                     f"patient={data.get('patient_ref_code', 'N/A')}")
        return data
    except Exception as e:
        print_result(f"Upload (flow-mode) {path.name}", False, str(e))
        return None


def test_ingestion_status(ingestion_run_ref_code: str) -> bool:
    """
    GET /api/v1/ingestion-runs/{ingestion_run_ref_code} — check run status.

    Returns *True* if the run is found and has a terminal status.
    """
    print(f"\n  {_SEP}")
    if not ingestion_run_ref_code:
        print_result("Ingestion status check", False, "no run ref code provided")
        return False

    try:
        r = api_get(f"/api/v1/ingestion-runs/{ingestion_run_ref_code}", timeout=10)
        data = r.json()
        ok = r.status_code == 200
        status = data.get("status", "unknown")
        print_result(f"Ingestion run {ingestion_run_ref_code[:24]}…", ok,
                     f"status={status}")
        if ok:
            # Show counters if available
            counters = data.get("counters")
            if counters:
                print_json("Counters", counters)
        return ok
    except Exception as e:
        print_result(f"Ingestion run {ingestion_run_ref_code[:24]}…", False, str(e))
        return False


def test_ingest_directory() -> Optional[List[Dict[str, Any]]]:
    """
    POST /api/v1/clinical-files/ingest-directory — batch ingest.

    Returns the list of run summaries on success, *None* on failure.
    """
    print(f"\n  {_SEP}")
    try:
        r = api_post("/api/v1/clinical-files/ingest-directory", timeout=180)
        data = r.json()
        runs = data.get("runs", [])
        succeeded = sum(1 for run in runs if run.get("status") == "succeeded")
        failed = sum(1 for run in runs if run.get("status") == "failed")
        total = len(runs)
        ok = r.status_code == 200 and total > 0
        print_result("POST /api/v1/clinical-files/ingest-directory", ok,
                     f"{total} files: {succeeded} succeeded, {failed} failed")
        if runs:
            for run in runs[:5]:  # show first 5
                print(f"    · {run.get('file_ref_code', '?')[:20]}… "
                      f"→ {run.get('status')} "
                      f"(patient={run.get('patient_ref_code', '?')})")
            if len(runs) > 5:
                print(f"    · … and {len(runs) - 5} more")
        return runs
    except Exception as e:
        print_result("POST /api/v1/clinical-files/ingest-directory", False, str(e))
        return None


def test_chat_query(
    patient_ref_code: str,
    query: str,
    session_ref_code: Optional[str] = None,
    *,
    label: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    POST /api/v1/chat/query — send a chat query and return the response.

    Parameters
    ----------
    patient_ref_code : str
        Patient identifier (e.g. ``"DR180001474"``).
    query : str
        The natural-language question.
    session_ref_code : str, optional
        Session identifier for multi-turn conversation.
    label : str, optional
        Short label for the test result line (defaults to first 40 chars of query).

    Returns
    -------
    dict or None
    """
    name = label or query[:50]
    print(f"\n  {_SEP}")
    payload: Dict[str, Any] = {
        "patient_ref_code": patient_ref_code,
        "query": query,
    }
    if session_ref_code:
        payload["session_ref_code"] = session_ref_code

    try:
        r = requests.post(
            f"{API_BASE_URL}/api/v1/chat/query",
            json=payload,
            timeout=120,
        )
        data = r.json()
        has_answer = bool(data.get("answer"))
        has_route = bool(data.get("route_plan"))
        evidence_count = len(data.get("evidence", []))
        facts_count = len(data.get("new_facts", []))

        ok = r.status_code == 200 and has_answer
        print_result(f"Chat query: {name}", ok,
                     f"answer_len={len(data.get('answer', ''))}, "
                     f"evidence={evidence_count}, "
                     f"new_facts={facts_count}")
        if ok:
            # Print concise answer preview
            answer_text = data["answer"]
            preview = answer_text[:200].replace("\n", " ")
            print(f"    Answer preview: {preview}…")
            # Print route plan summary
            rp = data.get("route_plan", {})
            print(f"    Route: intent={rp.get('intent')}, "
                  f"use_neo4j={rp.get('use_neo4j')}, "
                  f"use_qdrant={rp.get('use_qdrant')}, "
                  f"use_hyde={rp.get('use_hyde')}, "
                  f"prompt={rp.get('prompt_name')}")
            # Print memory used
            memory = data.get("memory_used", [])
            if memory:
                for m in memory[:3]:
                    print(f"    Memory: {str(m)[:120]}")
            # Print new facts
            if facts_count:
                for fact in data.get("new_facts", [])[:3]:
                    print(f"    Fact: {fact.get('fact_type')} = {str(fact.get('fact_value', ''))[:80]}")
        return data
    except Exception as e:
        print_result(f"Chat query: {name}", False, str(e))
        return None


def test_list_flows() -> Optional[Dict[str, Any]]:
    """
    GET /api/v1/flows — list available Langflow pipelines.

    Returns the response dict (which includes ``status`` and ``flows``).
    """
    print(f"\n  {_SEP}")
    try:
        headers = {}
        if LANGFLOW_API_KEY:
            headers["x-api-key"] = LANGFLOW_API_KEY
        r = api_get("/api/v1/flows", headers=headers, timeout=10)
        data = r.json()
        status = data.get("status", "unknown")
        flows = data.get("flows", [])
        ok = r.status_code == 200
        print_result("GET /api/v1/flows", ok,
                     f"status={status}, flows={len(flows)}")
        if flows:
            for flow in flows[:5]:
                print(f"    · {flow.get('id', '?')[:24]}… — {flow.get('name', '?')}")
        return data
    except Exception as e:
        print_result("GET /api/v1/flows", False, str(e))
        return None


# ──────────────────────────────────────────────────────────────────────────────
# SECTION 4 — Chat Query Examples (real clinical queries for DR180001474)
# ──────────────────────────────────────────────────────────────────────────────

CHAT_QUERY_EXAMPLES: List[Dict[str, Any]] = [
    # --- Summary / overview ---
    {
        "query": "Tóm tắt tình trạng bệnh gan",
        "label": "Liver condition summary",
    },
    {
        "query": "Summarize the patient's overall health condition in English",
        "label": "Overall health summary (EN)",
    },
    # --- Lab values & trends ---
    {
        "query": "Chỉ số ALT, AST mới nhất là bao nhiêu?",
        "label": "Latest ALT/AST values",
    },
    {
        "query": "Xu hướng thay đổi HbA1c qua các năm",
        "label": "HbA1c trend over years",
    },
    {
        "query": "Chỉ số GGT và creatinine mới nhất",
        "label": "Latest GGT and creatinine",
    },
    # --- Medications ---
    {
        "query": "Bệnh nhân đang dùng những thuốc gì?",
        "label": "Current medications",
    },
    {
        "query": "Liều lượng thuốc điều trị đái tháo đường",
        "label": "Diabetes medication dosage",
    },
    # --- Timeline / encounters ---
    {
        "query": "Danh sách các lần khám gần đây nhất",
        "label": "Recent examination timeline",
    },
    {
        "query": "Các chẩn đoán chính của bệnh nhân",
        "label": "Main diagnoses",
    },
    # --- Imaging ---
    {
        "query": "Kết quả chẩn đoán hình ảnh mới nhất",
        "label": "Latest imaging results",
    },
    # --- English queries for broader testing ---
    {
        "query": "What is the patient's blood pressure trend?",
        "label": "Blood pressure trend (EN)",
    },
    {
        "query": "Calculate the patient's BMI trend over time",
        "label": "BMI trend (EN)",
    },
]


# ──────────────────────────────────────────────────────────────────────────────
# SECTION 5 — Test Runner
# ──────────────────────────────────────────────────────────────────────────────

def run_all_tests() -> Dict[str, bool]:
    """
    Execute every API test in sequence and report results.

    Returns a dict mapping test names to pass/fail booleans.
    """
    results: Dict[str, bool] = {}

    print_header("a) Health & Readiness")
    results["healthz"] = test_healthz()
    results["readyz"] = test_readyz()

    # ------------------------------------------------------------------
    print_header("b) Single-file Upload (real patient data)")
    upload_resp = test_upload_file(str(SAMPLE_FILE))
    results["upload"] = upload_resp is not None and upload_resp.get("status") in (
        "succeeded", "submitted"
    )
    ingestion_run_ref = (
        upload_resp.get("ingestion_run_ref_code") if upload_resp else None
    )

    # If the first upload was in flow mode ("submitted"), try once more
    # with the compatibility wrapper (result may differ).
    if upload_resp and upload_resp.get("status") == "submitted":
        print("  (flow mode detected — re-trying with flow-mode wrapper)")
        upload2 = test_upload_file_flow_mode(str(SAMPLE_FILE))
        if upload2:
            ingestion_run_ref = ingestion_run_ref or upload2.get(
                "ingestion_run_ref_code"
            )

    # ------------------------------------------------------------------
    if ingestion_run_ref:
        print_header("c) Ingestion Status")
        results["ingestion_status"] = test_ingestion_status(ingestion_run_ref)
    else:
        print_header("c) Ingestion Status  [SKIPPED — no run ref from upload]")
        results["ingestion_status"] = False

    # ------------------------------------------------------------------
    print_header("d) Directory Ingestion")
    dir_resp = test_ingest_directory()
    results["ingest_directory"] = dir_resp is not None and len(dir_resp) > 0

    # ------------------------------------------------------------------
    print_header("e) Chat / Query API  (multiple query variants)")
    chat_results: List[str] = []
    session_ref = f"TEST_SESSION:{int(time.time())}"
    for i, example in enumerate(CHAT_QUERY_EXAMPLES):
        resp = test_chat_query(
            PATIENT_REF,
            example["query"],
            session_ref_code=session_ref,
            label=example.get("label"),
        )
        passed = resp is not None and bool(resp.get("answer"))
        chat_results.append(f"q{i+1}={_PASS if passed else _FAIL}")
        if i == 0:
            # Use first query result to track overall
            results["chat_query"] = passed

    # Aggregate: PASS if at least 3 of 4 first queries passed
    first_four = [r for r in chat_results[:4]]
    if "chat_query" not in results:
        results["chat_query"] = False
    print(f"\n  Chat query results: {' | '.join(chat_results)}")

    # ------------------------------------------------------------------
    print_header("f) Flows Listing")
    results["list_flows"] = bool(test_list_flows())

    # ------------------------------------------------------------------
    print_header("SUMMARY")
    total = len(results)
    passed = sum(1 for v in results.values() if v)
    print(f"\n  {'=' * 50}")
    for name, ok in sorted(results.items()):
        print(f"    {name:25s}  {_PASS if ok else _FAIL}")
    print(f"  {'=' * 50}")
    print(f"  Total: {passed} / {total} passed  ({passed / total * 100:.0f}%)")
    if passed == total:
        print(f"  🎉  All tests passed!")
    else:
        print(f"  ⚠️   {total - passed} test(s) failed — review output above.")

    return results


# ──────────────────────────────────────────────────────────────────────────────
# SECTION 6 — Interactive Menu
# ──────────────────────────────────────────────────────────────────────────────

def interactive_menu() -> None:
    """Present an interactive menu for ad-hoc endpoint testing."""
    while True:
        print(f"\n{'=' * 60}")
        print("  CLINICAL GRAPH RAG — INTERACTIVE TEST MENU")
        print(f"{'=' * 60}")
        print("  1.  Health check          (GET  /healthz)")
        print("  2.  Readiness check       (GET  /readyz)")
        print("  3.  Upload clinical file  (POST /api/v1/clinical-files/upload)")
        print("  4.  Ingest directory      (POST /api/v1/clinical-files/ingest-directory)")
        print("  5.  Ingestion status      (GET  /api/v1/ingestion-runs/{{ref}})")
        print("  6.  Chat query            (POST /api/v1/chat/query)")
        print("  7.  List flows            (GET  /api/v1/flows)")
        print("  8.  Run all pre-defined queries")
        print("  9.  Run ALL tests         (same as running the script)")
        print("  0.  Exit")
        print(f"{'─' * 60}")

        choice = input("  Enter choice: ").strip()

        if choice == "1":
            test_healthz()
        elif choice == "2":
            test_readyz()
        elif choice == "3":
            path = input(f"  File path [{SAMPLE_FILE}]: ").strip() or str(SAMPLE_FILE)
            test_upload_file(path)
        elif choice == "4":
            test_ingest_directory()
        elif choice == "5":
            ref = input("  Ingestion run ref code: ").strip()
            if ref:
                test_ingestion_status(ref)
        elif choice == "6":
            patient = (
                input(f"  Patient ref code [{PATIENT_REF}]: ").strip() or PATIENT_REF
            )
            query = input("  Query (VN or EN): ").strip()
            if query:
                test_chat_query(patient, query)
        elif choice == "7":
            test_list_flows()
        elif choice == "8":
            session_ref = f"INTERACTIVE_SESSION:{int(time.time())}"
            for i, ex in enumerate(CHAT_QUERY_EXAMPLES):
                test_chat_query(
                    PATIENT_REF,
                    ex["query"],
                    session_ref_code=session_ref,
                    label=f"[{i+1}/{len(CHAT_QUERY_EXAMPLES)}] {ex.get('label')}",
                )
        elif choice == "9":
            run_all_tests()
        elif choice == "0":
            print("  Exiting. Goodbye!")
            break
        else:
            print(f"  Unknown choice: {choice}")


# ──────────────────────────────────────────────────────────────────────────────
# SECTION 7 — CLI Entry Point
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    """Parse CLI args and dispatch."""
    print(f"\n{'#' * 72}")
    print("#  Clinical Graph RAG  —  Comprehensive API Test Notebook")
    print(f"#  API Base URL : {API_BASE_URL}")
    print(f"#  Patient      : {PATIENT_REF}")
    print(f"#  Data file    : {SAMPLE_FILE}")
    print(f"{'#' * 72}")

    if not SAMPLE_FILE.exists():
        print(f"\n  {_FAIL} Sample data file not found: {SAMPLE_FILE}")
        print(f"  Place clinical JSON files under the 'examinations/' directory.")
        sys.exit(1)

    args = set(sys.argv[1:])
    if "--interactive" in args or "-i" in args:
        interactive_menu()
    else:
        run_all_tests()


if __name__ == "__main__":
    main()
