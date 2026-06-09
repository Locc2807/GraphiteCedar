# Clinical Graph RAG - Interactive API Testing Notebook
# Load .env file to get secrets automatically

import requests
import json
import os
from pathlib import Path
from typing import Dict, Any, Optional

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 1: Load Environment & Configuration
# ──────────────────────────────────────────────────────────────────────────────

def load_env(filepath: str = ".env") -> Dict[str, str]:
    """Load key=value pairs from .env file."""
    env = {}
    path = Path(filepath)
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                env[key] = value
    return env

ENV = load_env()

# Base URLs
API_BASE_URL = f"http://localhost:{ENV.get('API_HOST_PORT', '8000')}"
LANGFLOW_URL = f"http://localhost:{ENV.get('LANGFLOW_HOST_PORT', '17860')}"
QDRANT_URL = ENV.get("QDRANT_URL", "http://localhost:6333")
NEO4J_URI = ENV.get("NEO4J_URI", "bolt://localhost:7687")

# Secrets
OPENAI_API_KEY = ENV.get("OPENAI_API_KEY", "")
EMBEDDING_API_KEY = ENV.get("EMBEDDING_API_KEY", "")
RERANKER_API_KEY = ENV.get("RERANKER_API_KEY", "")
LANGFLOW_API_KEY = ENV.get("LANGFLOW_API_KEY", "")

print("=" * 60)
print("Clinical Graph RAG - Interactive API Test Notebook")
print("=" * 60)
print(f"\nAPI Base URL: {API_BASE_URL}")
print(f"Langflow URL: {LANGFLOW_URL}")
print(f"Qdrant URL: {QDRANT_URL}")
print(f"Neo4j URI: {NEO4J_URI}")
print(f"\nSecrets loaded: OPENAI_API_KEY={'✓' if OPENAI_API_KEY else '✗'}, EMBEDDING_API_KEY={'✓' if EMBEDDING_API_KEY else '✗'}")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 2: Health & Readiness Checks
# ──────────────────────────────────────────────────────────────────────────────

def test_health():
    """Test /healthz endpoint"""
    print("\n--- Testing /healthz ---")
    try:
        r = requests.get(f"{API_BASE_URL}/healthz", timeout=5)
        print(f"Status: {r.status_code}")
        print(f"Response: {r.json()}")
        return r.status_code == 200
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def test_readyz():
    """Test /readyz endpoint"""
    print("\n--- Testing /readyz ---")
    try:
        r = requests.get(f"{API_BASE_URL}/readyz", timeout=5)
        print(f"Status: {r.status_code}")
        data = r.json()
        print(f"Response: {json.dumps(data, indent=2)}")
        return data.get("status") == "ready"
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 3: File Upload & Ingestion
# ──────────────────────────────────────────────────────────────────────────────

def upload_clinical_file(filepath: str) -> Optional[Dict[str, Any]]:
    """Upload a clinical JSON file via multipart form."""
    print(f"\n--- Uploading {filepath} ---")
    path = Path(filepath)
    if not path.exists():
        print(f"❌ File not found: {filepath}")
        return None
    
    try:
        with open(path, "rb") as f:
            files = {"file": (path.name, f, "application/json")}
            r = requests.post(f"{API_BASE_URL}/api/v1/clinical-files/upload", files=files, timeout=30)
        print(f"Status: {r.status_code}")
        data = r.json()
        print(f"Response: {json.dumps(data, indent=2)}")
        return data
    except Exception as e:
        print(f"❌ Error: {e}")
        return None

def get_ingestion_status(ingestion_run_ref_code: str) -> Optional[Dict[str, Any]]:
    """Get status of an ingestion run."""
    print(f"\n--- Checking ingestion status: {ingestion_run_ref_code} ---")
    try:
        r = requests.get(f"{API_BASE_URL}/api/v1/ingestion-runs/{ingestion_run_ref_code}", timeout=10)
        print(f"Status: {r.status_code}")
        data = r.json()
        print(f"Response: {json.dumps(data, indent=2)}")
        return data
    except Exception as e:
        print(f"❌ Error: {e}")
        return None

def ingest_directory():
    """Trigger directory ingestion."""
    print("\n--- Ingesting directory ---")
    try:
        r = requests.post(f"{API_BASE_URL}/api/v1/clinical-files/ingest-directory", timeout=120)
        print(f"Status: {r.status_code}")
        data = r.json()
        print(f"Response: {json.dumps(data, indent=2)}")
        return data
    except Exception as e:
        print(f"❌ Error: {e}")
        return None

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 4: Chat / Query
# ──────────────────────────────────────────────────────────────────────────────

def chat_query(patient_ref_code: str, query: str, session_ref_code: Optional[str] = None):
    """Send a chat query to the API."""
    print(f"\n--- Chat Query: {query} ---")
    payload = {
        "patient_ref_code": patient_ref_code,
        "query": query,
    }
    if session_ref_code:
        payload["session_ref_code"] = session_ref_code
    
    try:
        r = requests.post(
            f"{API_BASE_URL}/api/v1/chat/query",
            json=payload,
            timeout=60,
        )
        print(f"Status: {r.status_code}")
        data = r.json()
        print(f"Answer: {data.get('answer', 'N/A')}")
        print(f"Route Plan: {json.dumps(data.get('route_plan', {}), indent=2)}")
        print(f"Evidence Count: {len(data.get('evidence', []))}")
        print(f"Memory Used: {len(data.get('memory_used', []))}")
        return data
    except Exception as e:
        print(f"❌ Error: {e}")
        return None

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 5: Langflow Flow Management
# ──────────────────────────────────────────────────────────────────────────────

def list_flows():
    """List all Langflow flows."""
    print("\n--- Listing Langflow Flows ---")
    try:
        headers = {}
        if LANGFLOW_API_KEY:
            headers["x-api-key"] = LANGFLOW_API_KEY
        r = requests.get(f"{API_BASE_URL}/api/v1/flows", headers=headers, timeout=10)
        print(f"Status: {r.status_code}")
        data = r.json()
        print(f"Response: {json.dumps(data, indent=2)}")
        return data
    except Exception as e:
        print(f"❌ Error: {e}")
        return None

def get_flow(flow_id: str):
    """Get a specific flow by ID."""
    print(f"\n--- Getting Flow: {flow_id} ---")
    try:
        headers = {}
        if LANGFLOW_API_KEY:
            headers["x-api-key"] = LANGFLOW_API_KEY
        r = requests.get(f"{API_BASE_URL}/api/v1/flows/{flow_id}", headers=headers, timeout=10)
        print(f"Status: {r.status_code}")
        data = r.json()
        print(f"Response: {json.dumps(data, indent=2)}")
        return data
    except Exception as e:
        print(f"❌ Error: {e}")
        return None

def run_flow(flow_id: str, payload: Dict[str, Any]):
    """Run a Langflow flow by ID."""
    print(f"\n--- Running Flow: {flow_id} ---")
    try:
        headers = {}
        if LANGFLOW_API_KEY:
            headers["x-api-key"] = LANGFLOW_API_KEY
        r = requests.post(
            f"{API_BASE_URL}/api/v1/flows/{flow_id}/run",
            json=payload,
            headers=headers,
            timeout=60,
        )
        print(f"Status: {r.status_code}")
        data = r.json()
        print(f"Response: {json.dumps(data, indent=2)}")
        return data
    except Exception as e:
        print(f"❌ Error: {e}")
        return None

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 6: Direct Database Checks
# ──────────────────────────────────────────────────────────────────────────────

def check_qdrant_collection():
    """Check Qdrant collection info."""
    print(f"\n--- Checking Qdrant Collection ---")
    try:
        r = requests.get(f"{QDRANT_URL}/collections/clinical_chunks", timeout=10)
        print(f"Status: {r.status_code}")
        data = r.json()
        print(f"Response: {json.dumps(data, indent=2)}")
        return data
    except Exception as e:
        print(f"❌ Error: {e}")
        return None

def check_qdrant_points(limit: int = 5):
    """List some points in Qdrant collection."""
    print(f"\n--- Checking Qdrant Points (limit={limit}) ---")
    try:
        payload = {
            "limit": limit,
            "with_payload": True,
            "with_vector": False,
        }
        r = requests.post(
            f"{QDRANT_URL}/collections/clinical_chunks/points/scroll",
            json=payload,
            timeout=10,
        )
        print(f"Status: {r.status_code}")
        data = r.json()
        print(f"Response: {json.dumps(data, indent=2)}")
        return data
    except Exception as e:
        print(f"❌ Error: {e}")
        return None

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 7: System Initialization
# ──────────────────────────────────────────────────────────────────────────────

def init_system():
    """Trigger system initialization (PostgreSQL schema, Neo4j constraints, Qdrant collection)."""
    print("\n--- Initializing System ---")
    print("Run: docker compose run --rm api python -m clinical_rag.init_system")
    print("Or: curl -X POST http://localhost:8000/api/v1/system/init")
    # Note: This endpoint may not exist; the CLI is the primary way

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 8: Interactive Test Runner
# ──────────────────────────────────────────────────────────────────────────────

def run_all_tests():
    """Run all basic tests in sequence."""
    print("\n" + "=" * 60)
    print("RUNNING ALL TESTS")
    print("=" * 60)
    
    results = {}
    
    # Health checks
    results["healthz"] = test_health()
    results["readyz"] = test_readyz()
    
    # Upload test
    upload_result = upload_clinical_file("examinations/DR180001474.json")
    results["upload"] = upload_result is not None and upload_result.get("status") == "succeeded"
    
    # Ingestion status
    if upload_result and upload_result.get("ingestion_run_ref_code"):
        status = get_ingestion_status(upload_result["ingestion_run_ref_code"])
        results["ingestion_status"] = status is not None
    
    # Chat query
    chat_result = chat_query("DR180001474", "Tóm tắt tình trạng bệnh gan")
    results["chat"] = chat_result is not None and chat_result.get("answer") is not None
    
    # Langflow flows
    flows = list_flows()
    results["flows"] = flows is not None
    
    # Qdrant
    qdrant = check_qdrant_collection()
    results["qdrant"] = qdrant is not None
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    for name, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{name:20s}: {status}")
    
    total = len(results)
    passed = sum(1 for v in results.values() if v)
    print(f"\nTotal: {passed}/{total} passed")
    
    return results

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 9: Interactive Menu
# ──────────────────────────────────────────────────────────────────────────────

def interactive_menu():
    """Interactive menu for testing individual endpoints."""
    while True:
        print("\n" + "=" * 60)
        print("INTERACTIVE TEST MENU")
        print("=" * 60)
        print("1. Health Check (/healthz)")
        print("2. Ready Check (/readyz)")
        print("3. Upload Clinical File")
        print("4. Check Ingestion Status")
        print("5. Ingest Directory")
        print("6. Chat Query")
        print("7. List Langflow Flows")
        print("8. Get Flow by ID")
        print("9. Run Flow")
        print("10. Check Qdrant Collection")
        print("11. Check Qdrant Points")
        print("12. Run All Tests")
        print("0. Exit")
        
        choice = input("\nEnter choice: ").strip()
        
        if choice == "1":
            test_health()
        elif choice == "2":
            test_readyz()
        elif choice == "3":
            filepath = input("Enter file path (default: examinations/DR180001474.json): ").strip()
            if not filepath:
                filepath = "examinations/DR180001474.json"
            upload_clinical_file(filepath)
        elif choice == "4":
            ref = input("Enter ingestion_run_ref_code: ").strip()
            if ref:
                get_ingestion_status(ref)
        elif choice == "5":
            ingest_directory()
        elif choice == "6":
            patient = input("Enter patient_ref_code (default: DR180001474): ").strip()
            if not patient:
                patient = "DR180001474"
            query = input("Enter query (default: Tóm tắt tình trạng bệnh gan): ").strip()
            if not query:
                query = "Tóm tắt tình trạng bệnh gan"
            chat_query(patient, query)
        elif choice == "7":
            list_flows()
        elif choice == "8":
            flow_id = input("Enter flow_id: ").strip()
            if flow_id:
                get_flow(flow_id)
        elif choice == "9":
            flow_id = input("Enter flow_id: ").strip()
            if flow_id:
                payload_str = input("Enter payload JSON (default: {}): ").strip()
                try:
                    payload = json.loads(payload_str) if payload_str else {}
                except:
                    payload = {}
                run_flow(flow_id, payload)
        elif choice == "10":
            check_qdrant_collection()
        elif choice == "11":
            limit = input("Enter limit (default: 5): ").strip()
            try:
                limit = int(limit) if limit else 5
            except:
                limit = 5
            check_qdrant_points(limit)
        elif choice == "12":
            run_all_tests()
        elif choice == "0":
            print("Exiting...")
            break
        else:
            print("Invalid choice!")

# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n🚀 Clinical Graph RAG API Testing Notebook")
    print("\nOptions:")
    print("1. Run all tests automatically")
    print("2. Interactive menu")
    
    mode = input("\nEnter mode (1 or 2, default: 1): ").strip()
    if mode == "2":
        interactive_menu()
    else:
        run_all_tests()
