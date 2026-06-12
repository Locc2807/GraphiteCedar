"""Build Langflow flows for Clinical Graph RAG using the Langflow SDK."""
import json
import sys

from langflow_sdk import Client

BASE_URL = "http://localhost:17860"
API_KEY = "sk-jXwVSV-1Eubf6R9FXCVX8vcnW6JwGTSB-EDpl_UyvAk"  # Replace with your actual API key

client = Client(BASE_URL, api_key=API_KEY)

# ============================================================================
# 1. INGEST FLOW
# ============================================================================

ingest_flow_data = {
    "nodes": [
        {
            "id": "ReadFile-1",
            "type": "genericNode",
            "position": {"x": 0, "y": 200},
            "data": {
                "type": "ReadFile",
                "node": {
                    "type": "ReadFile",
                    "display_name": "Read File",
                    "template": {
                        "path": {"value": ""},
                    },
                },
                "id": "ReadFile-1",
            },
        },
        {
            "id": "ClinicalDocumentWriter-1",
            "type": "genericNode",
            "position": {"x": 400, "y": 200},
            "data": {
                "type": "ClinicalDocumentWriter",
                "node": {
                    "type": "ClinicalDocumentWriter",
                    "display_name": "Clinical Document Writer",
                },
                "id": "ClinicalDocumentWriter-1",
            },
        },
        {
            "id": "ClinicalChunkBuilder-1",
            "type": "genericNode",
            "position": {"x": 800, "y": 100},
            "data": {
                "type": "ClinicalChunkBuilder",
                "node": {
                    "type": "ClinicalChunkBuilder",
                    "display_name": "Clinical Chunk Builder",
                },
                "id": "ClinicalChunkBuilder-1",
            },
        },
        {
            "id": "ClinicalEmbedder-1",
            "type": "genericNode",
            "position": {"x": 1200, "y": 100},
            "data": {
                "type": "ClinicalEmbedder",
                "node": {
                    "type": "ClinicalEmbedder",
                    "display_name": "Clinical Embedder",
                },
                "id": "ClinicalEmbedder-1",
            },
        },
        {
            "id": "QdrantUpserter-1",
            "type": "genericNode",
            "position": {"x": 1600, "y": 100},
            "data": {
                "type": "QdrantUpserter",
                "node": {
                    "type": "QdrantUpserter",
                    "display_name": "Qdrant Upserter",
                },
                "id": "QdrantUpserter-1",
            },
        },
        {
            "id": "Neo4jGraphBuilder-1",
            "type": "genericNode",
            "position": {"x": 800, "y": 400},
            "data": {
                "type": "Neo4jGraphBuilder",
                "node": {
                    "type": "Neo4jGraphBuilder",
                    "display_name": "Neo4j Graph Builder",
                },
                "id": "Neo4jGraphBuilder-1",
            },
        },
    ],
    "edges": [],
    "viewport": {"x": 0, "y": 0, "zoom": 0.8},
}

# Create ingest flow
try:
    resp = client._request("POST", "/api/v1/flows/", json={
        "name": "Clinical Ingest Flow",
        "description": "Ingest clinical JSON: Read File → Document Writer → PG → Chunk Builder → Embedder → Qdrant → Graph Builder → Neo4j",
        "data": ingest_flow_data,
        "is_component": False,
    })
    ingest_flow = resp.json()
    ingest_flow_id = ingest_flow["id"]
    print(f"✓ Ingest flow created: {ingest_flow_id}")
except Exception as e:
    print(f"✗ Ingest flow creation failed: {e}")
    sys.exit(1)

# ============================================================================
# 2. CHAT FLOW
# ============================================================================

chat_flow_data = {
    "nodes": [
        {
            "id": "ChatInput-1",
            "type": "genericNode",
            "position": {"x": 0, "y": 200},
            "data": {
                "type": "ChatInput",
                "node": {"type": "ChatInput", "display_name": "Chat Input"},
                "id": "ChatInput-1",
            },
        },
        {
            "id": "QueryPipelineComponent-1",
            "type": "genericNode",
            "position": {"x": 400, "y": 200},
            "data": {
                "type": "QueryPipelineComponent",
                "node": {
                    "type": "QueryPipelineComponent",
                    "display_name": "Query Pipeline",
                },
                "id": "QueryPipelineComponent-1",
            },
        },
        {
            "id": "ChatOutput-1",
            "type": "genericNode",
            "position": {"x": 800, "y": 200},
            "data": {
                "type": "ChatOutput",
                "node": {"type": "ChatOutput", "display_name": "Chat Output"},
                "id": "ChatOutput-1",
            },
        },
    ],
    "edges": [],
    "viewport": {"x": 0, "y": 0, "zoom": 0.8},
}

# Create chat flow
try:
    resp = client._request("POST", "/api/v1/flows/", json={
        "name": "Clinical Chat Flow",
        "description": "Chat flow: ChatInput → Query Pipeline (analyze→retrieve→rerank→fuse→generate→validate) → ChatOutput",
        "data": chat_flow_data,
        "is_component": False,
    })
    chat_flow = resp.json()
    chat_flow_id = chat_flow["id"]
    print(f"✓ Chat flow created: {chat_flow_id}")
except Exception as e:
    print(f"✗ Chat flow creation failed: {e}")
    sys.exit(1)

# ============================================================================
# SUMMARY
# ============================================================================
print(f"\n=== FLOWS CREATED ===")
print(f"Ingest Flow: {ingest_flow_id}")
print(f"Chat Flow:   {chat_flow_id}")
print(f"\nAccess at:")
print(f"  http://localhost:17860/flow/{ingest_flow_id}")
print(f"  http://localhost:17860/flow/{chat_flow_id}")
