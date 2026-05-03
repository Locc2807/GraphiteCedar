"""
ChromaDB Client Module
Manages the connection to and operations on ChromaDB.
"""
import chromadb
from chromadb.config import Settings
from typing import List, Dict, Optional
import logging

from config.config import Config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ChromaDBClient:
    """
    Client for interacting with ChromaDB.
    Manages collection, insert, query, and delete operations.
    """
    
    def __init__(self, persist_directory: Optional[str] = None, collection_name: Optional[str] = None):
        """
        Initialize the ChromaDB client.

        Args:
            persist_directory: Database persistence path (defaults to config)
            collection_name: Collection name (defaults to config)
        """
        self.persist_directory = persist_directory or Config.CHROMA_DB_PATH
        self.collection_name = collection_name or Config.COLLECTION_NAME
        
        # Initialize the ChromaDB client with persistent storage
        self.client = chromadb.PersistentClient(
            path=self.persist_directory,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        logger.info(f"ChromaDB client initialized at: {self.persist_directory}")
        
        # Create or retrieve the collection
        self.collection = None
    
    def create_collection(self, embedding_function=None, metadata: Optional[Dict] = None):
        """
        Create or retrieve the collection.

        Args:
            embedding_function: Embedding function (defaults to Chroma's default)
            metadata: Collection metadata
        """
        try:
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                embedding_function=embedding_function,
                metadata=metadata or {"description": "Company knowledge base for RAG"}
            )
            logger.info(f"Collection '{self.collection_name}' ready")
            return self.collection
        except Exception as e:
            logger.error(f"Error creating collection: {e}")
            raise
    
    def add_documents(
        self,
        documents: List[str],
        metadatas: Optional[List[Dict]] = None,
        ids: Optional[List[str]] = None
    ):
        """
        Add documents to the collection.

        Args:
            documents: List of document texts
            metadatas: Metadata list corresponding to each document
            ids: Document IDs (auto-generated if omitted)
        """
        if not self.collection:
            raise ValueError("Collection has not been initialized. Call create_collection() first.")
        
        try:
            # Auto-generate IDs if none are provided
            if ids is None:
                ids = [f"doc_{i}" for i in range(len(documents))]
            
            self.collection.add(
                documents=documents,
                metadatas=metadatas,
                ids=ids
            )
            logger.info(f"Added {len(documents)} documents to the collection")
        except Exception as e:
            logger.error(f"Error adding documents: {e}")
            raise
    
    def query(
        self,
        query_texts: List[str],
        n_results: int = 5,
        where: Optional[Dict] = None,
        where_document: Optional[Dict] = None
    ) -> Dict:
        """
        Query documents from the collection.

        Args:
            query_texts: List of query texts
            n_results: Number of results to return
            where: Metadata filter
            where_document: Document-content filter

        Returns:
            Dictionary containing the query results
        """
        if not self.collection:
            raise ValueError("Collection has not been initialized. Call create_collection() first.")
        
        try:
            results = self.collection.query(
                query_texts=query_texts,
                n_results=n_results,
                where=where,
                where_document=where_document
            )
            logger.info(f"Query succeeded with {len(results['ids'][0])} results")
            return results
        except Exception as e:
            logger.error(f"Error querying: {e}")
            raise
    
    def get_collection_stats(self) -> Dict:
        """Get collection statistics."""
        if not self.collection:
            raise ValueError("Collection has not been initialized.")
        
        count = self.collection.count()
        return {
            "name": self.collection_name,
            "count": count,
            "metadata": self.collection.metadata
        }
    
    def delete_collection(self):
        """Delete the collection."""
        try:
            self.client.delete_collection(name=self.collection_name)
            logger.info(f"Deleted collection '{self.collection_name}'")
        except Exception as e:
            logger.error(f"Error deleting collection: {e}")
            raise
    
    def reset_database(self):
        """Reset the entire database. Use with caution."""
        try:
            self.client.reset()
            logger.warning("The entire database has been reset.")
        except Exception as e:
            logger.error(f"Error resetting database: {e}")
            raise


if __name__ == "__main__":
    # Test ChromaDB client
    print("Testing ChromaDB Client...")
    
    # Initialize the client
    chroma_client = ChromaDBClient()
    
    # Create the collection
    chroma_client.create_collection()
    
    # Test adding documents
    test_docs = [
        "ChromaDB là một vector database mạnh mẽ cho RAG applications.",
        "Python là ngôn ngữ lập trình phổ biến cho AI và Machine Learning.",
        "LangChain giúp xây dựng ứng dụng LLM một cách dễ dàng."
    ]
    
    test_metadata = [
        {"source": "docs", "topic": "database"},
        {"source": "docs", "topic": "programming"},
        {"source": "docs", "topic": "ai"}
    ]
    
    chroma_client.add_documents(
        documents=test_docs,
        metadatas=test_metadata
    )
    
    # Test query
    results = chroma_client.query(
        query_texts=["vector database"],
        n_results=2
    )
    
    print("\nQuery Results:")
    print(f"Documents: {results['documents']}")
    print(f"Distances: {results['distances']}")
    
    # Stats
    stats = chroma_client.get_collection_stats()
    print(f"\nCollection Stats: {stats}")
