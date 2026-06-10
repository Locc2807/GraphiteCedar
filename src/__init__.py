"""Clinical Graph RAG service modules.

Public re-exports for convenience. Import from subpackages directly for
new code: ``src.config``, ``src.parsing``, ``src.ingestion``, ``src.retrieval``,
``src.app``.
"""
from __future__ import annotations

from config.config import Settings, get_settings
from config.models import (
    ClinicalChunk,
    DrugItem,
    EntityMention,
    ImageReport,
    LabItem,
    LabPanel,
    NormalizedClinicalBundle,
    NormalizedExam,
    ParsedClinicalFile,
    ParsedExam,
    Prescription,
)
from config.clients import (
    EmbeddingClient,
    LLMClient,
    Neo4jClient,
    QdrantClient,
)
from langflow_sdk import Client as LangflowClient
from config.qdrant_payload import build_qdrant_payload, make_qdrant_point_id
from ingestion.chunks import build_chunks
from ingestion.entity_detector import detect_entities
from ingestion.init_system import initialize_system, main as init_system_main
from ingestion.neo4j_mapper import GraphProjection, build_graph_projection
from ingestion.postgres_repo import PostgresRepository
from ingestion.service import IngestionService
from parsing.abnormal import detect_abnormal
from parsing.normalizer import normalize_bundle, normalize_exam, parse_number
from parsing.parser import parse_clinical_json

__all__ = [
    # Config
    "Settings",
    "get_settings",
    # Models
    "ClinicalChunk",
    "DrugItem",
    "EntityMention",
    "ImageReport",
    "LabItem",
    "LabPanel",
    "NormalizedClinicalBundle",
    "NormalizedExam",
    "ParsedClinicalFile",
    "ParsedExam",
    "Prescription",
    # Clients
    "EmbeddingClient",
    "LangflowClient",
    "LLMClient",
    "Neo4jClient",
    "QdrantClient",
    # Qdrant payload
    "build_qdrant_payload",
    "make_qdrant_point_id",
    # Parsing
    "detect_abnormal",
    "normalize_bundle",
    "normalize_exam",
    "parse_number",
    "parse_clinical_json",
    # Ingestion
    "build_chunks",
    "detect_entities",
    "build_graph_projection",
    "GraphProjection",
    "IngestionService",
    "initialize_system",
    "init_system_main",
    "PostgresRepository",
]
