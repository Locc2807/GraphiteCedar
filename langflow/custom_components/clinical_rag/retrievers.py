"""Backward compatibility stub — re-export from query and memory subfolders."""
from .memory.retrievers import FactMemoryRetriever  # noqa: F401
from .query.retrievers import Neo4jClinicalRetriever, PatientResolver, QdrantHybridRetriever  # noqa: F401
