"""
RAG Retriever Module
Retrieves relevant documents for RAG applications.
"""
import logging
from typing import List, Dict, Optional

from src.vectordb.chroma_client import ChromaDBClient
from config.config import Config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RAGRetriever:
    """
    Retriever for RAG applications.
    Searches for and returns relevant documents based on a query.
    """
    
    def __init__(
        self,
        chroma_client: Optional[ChromaDBClient] = None,
        top_k: int = None,
        similarity_threshold: float = None
    ):
        """
        Initialize the RAGRetriever.

        Args:
            chroma_client: ChromaDB client (created automatically if omitted)
            top_k: Number of results to return (defaults to config)
            similarity_threshold: Similarity threshold (defaults to config)
        """
        self.chroma_client = chroma_client or ChromaDBClient()
        self.top_k = top_k or Config.TOP_K_RESULTS
        self.similarity_threshold = similarity_threshold or Config.SIMILARITY_THRESHOLD
        
        # Create or retrieve the collection
        self.chroma_client.create_collection()
        
        logger.info(
            f"RAGRetriever initialized (top_k={self.top_k}, threshold={self.similarity_threshold})"
        )
    
    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter_metadata: Optional[Dict] = None
    ) -> List[Dict]:
        """
        Retrieve relevant documents for a query.

        Args:
            query: Query text
            top_k: Number of results (overrides the default)
            filter_metadata: Metadata filter

        Returns:
            List of relevant documents with scores
        """
        k = top_k or self.top_k
        
        logger.info(f"Retrieving documents for query: '{query[:50]}...'")
        
        # Query ChromaDB
        results = self.chroma_client.query(
            query_texts=[query],
            n_results=k,
            where=filter_metadata
        )
        
        # Format the results
        retrieved_docs = []
        
        if results['ids'] and len(results['ids'][0]) > 0:
            for i in range(len(results['ids'][0])):
                doc_id = results['ids'][0][i]
                document = results['documents'][0][i]
                distance = results['distances'][0][i]
                metadata = results['metadatas'][0][i] if results['metadatas'] else {}
                
                # Convert distance to a similarity score (0-1)
                # ChromaDB uses L2 distance, where smaller values mean higher similarity
                similarity_score = 1 / (1 + distance)
                
                # Filter by threshold
                if similarity_score >= self.similarity_threshold:
                    retrieved_docs.append({
                        "id": doc_id,
                        "text": document,
                        "metadata": metadata,
                        "similarity_score": similarity_score,
                        "distance": distance
                    })
        
        logger.info(f"Retrieved {len(retrieved_docs)} relevant documents")
        return retrieved_docs
    
    def retrieve_with_context(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter_metadata: Optional[Dict] = None
    ) -> str:
        """
        Retrieve documents and format them as a context string for an LLM.

        Args:
            query: Query text
            top_k: Number of results
            filter_metadata: Metadata filter

        Returns:
            Context string formatted for an LLM
        """
        docs = self.retrieve(query, top_k, filter_metadata)
        
        if not docs:
            return "No relevant information found."
        
        # Format context
        context_parts = []
        for i, doc in enumerate(docs, 1):
            source = doc['metadata'].get('source', 'Unknown')
            text = doc['text']
            score = doc['similarity_score']
            
            context_parts.append(
                f"[Document {i}] (Source: {source}, Relevance: {score:.2f})\n{text}"
            )
        
        context = "\n\n---\n\n".join(context_parts)
        return context
    
    def retrieve_by_metadata(
        self,
        metadata_filter: Dict,
        limit: int = 10
    ) -> List[Dict]:
        """
        Retrieve documents using a metadata filter only, without query text.

        Args:
            metadata_filter: Filter conditions
            limit: Maximum number of results

        Returns:
            List of documents matching the filter
        """
        logger.info(f"Retrieving by metadata: {metadata_filter}")
        
        # Query with empty text but with a where filter
        results = self.chroma_client.collection.get(
            where=metadata_filter,
            limit=limit
        )
        
        # Format the results
        retrieved_docs = []
        if results['ids']:
            for i in range(len(results['ids'])):
                retrieved_docs.append({
                    "id": results['ids'][i],
                    "text": results['documents'][i],
                    "metadata": results['metadatas'][i] if results['metadatas'] else {}
                })
        
        logger.info(f"Retrieved {len(retrieved_docs)} documents by metadata")
        return retrieved_docs
    
    def get_similar_documents(
        self,
        document_id: str,
        top_k: int = 5
    ) -> List[Dict]:
        """
        Find documents similar to a given document.

        Args:
            document_id: Source document ID
            top_k: Number of similar documents

        Returns:
            List of similar documents
        """
        # Load the source document
        result = self.chroma_client.collection.get(ids=[document_id])
        
        if not result['documents']:
            logger.warning(f"Document {document_id} not found")
            return []
        
        original_text = result['documents'][0]
        
        # Query to find similar documents
        return self.retrieve(original_text, top_k=top_k + 1)[1:]  # Skip the source document


if __name__ == "__main__":
    # Test RAGRetriever
    print("Testing RAGRetriever...")
    
    # Initialize the retriever
    retriever = RAGRetriever()
    
    # Test retrieval (assumes the database already contains data from a previous test)
    query = "vector database cho AI"
    
    print(f"\nQuery: {query}")
    
    # Retrieve documents
    docs = retriever.retrieve(query, top_k=3)
    
    print(f"\nFound {len(docs)} relevant documents:")
    for i, doc in enumerate(docs, 1):
        print(f"\n--- Document {i} ---")
        print(f"ID: {doc['id']}")
        print(f"Similarity: {doc['similarity_score']:.3f}")
        print(f"Text: {doc['text'][:100]}...")
        print(f"Metadata: {doc['metadata']}")
    
    # Test retrieve with context
    print("\n\nContext for LLM:")
    context = retriever.retrieve_with_context(query, top_k=2)
    print(context)
