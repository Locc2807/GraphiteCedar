"""Clinical RAG Langflow wrappers.

Components are organized by category:
- ingestion/ : Ingestion pipeline components
- query/ : Query and retrieval components
- generation/ : Generation and synthesis components
- memory/ : Memory and fact extraction components
- llm/ : LLM wrapper components
- rerank/ : Reranker components
"""

# Re-export all components for backward compatibility

# Ingestion components
from .ingestion.ingestion_parser import ClinicalJsonParser
from .ingestion.normalizer import ClinicalNormalizer
from .ingestion.abnormal_detector import AbnormalLabDetector
from .ingestion.chunk_builder import ClinicalChunkBuilder
from .ingestion.neo4j_graph import Neo4jClinicalGraphUpserter
from .ingestion.qdrant_upserter import QdrantClinicalChunksUpserter
from .ingestion.storage import PostgresRawFileWriter, PostgresClinicalUpserter, PostgresChunkFetcher
from .ingestion.embedder import BgeM3Embedder

# Query components
from .query.query_router import ClinicalQueryRouter
from .query.retrievers import PatientResolver, Neo4jClinicalRetriever, QdrantHybridRetriever
from .query.reranker import ClinicalReranker, PromptSelector

# Generation components
from .generation.generation import HyDEGenerator, AnswerSynthesizer

# Memory components
from .memory.fact_memory import FactExtractor
from .memory.fact_upserter import FactNodeUpserter
from .memory.retrievers import FactMemoryRetriever

# LLM components (require Langflow dependencies)
try:
    from .generation.llm import OpenAICompatibleChatModel
except Exception:
    OpenAICompatibleChatModel = None

# Rerank components (require Langflow dependencies)
try:
    from .rerank.reranker import NvidiaRerankComponent
except Exception:
    NvidiaRerankComponent = None

__all__ = [
    "ClinicalJsonParser",
    "ClinicalNormalizer",
    "AbnormalLabDetector",
    "ClinicalChunkBuilder",
    "Neo4jClinicalGraphUpserter",
    "QdrantClinicalChunksUpserter",
    "PostgresRawFileWriter",
    "PostgresClinicalUpserter",
    "PostgresChunkFetcher",
    "BgeM3Embedder",
    "ClinicalQueryRouter",
    "PatientResolver",
    "Neo4jClinicalRetriever",
    "QdrantHybridRetriever",
    "ClinicalReranker",
    "PromptSelector",
    "HyDEGenerator",
    "AnswerSynthesizer",
    "FactExtractor",
    "FactNodeUpserter",
    "FactMemoryRetriever",
    "OpenAICompatibleChatModel",
    "NvidiaRerankComponent",
]
