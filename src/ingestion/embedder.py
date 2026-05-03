"""
Text Embedder Module
Standalone module for generating text embeddings.
"""
import logging
from typing import List, Union, Optional
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TextEmbedder:
    """
    Text embedder based on sentence-transformers.
    This module is standalone and does not depend on the other modules.
    """
    
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
        batch_size: int = 32
    ):
        """
        Initialize the TextEmbedder.

        Args:
            model_name: Sentence-transformers model name
            device: 'cpu' or 'cuda'
            batch_size: Batch size used for embedding generation
        """
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.model = None
        
        logger.info(f"TextEmbedder initialized (model={model_name}, device={device})")
    
    def _load_model(self):
        """Lazily load the model."""
        if self.model is None:
            try:
                from sentence_transformers import SentenceTransformer
                logger.info(f"Loading model: {self.model_name}")
                self.model = SentenceTransformer(self.model_name, device=self.device)
                logger.info("Model loaded successfully")
            except Exception as e:
                logger.error(f"Error loading model: {e}")
                raise
    
    def embed(self, text: str) -> np.ndarray:
        """
        Generate an embedding for a single text.

        Args:
            text: Input text

        Returns:
            Embedding vector as a NumPy array
        """
        self._load_model()
        
        try:
            embedding = self.model.encode(text, convert_to_numpy=True)
            return embedding
        except Exception as e:
            logger.error(f"Error generating embedding: {e}")
            raise
    
    def embed_batch(
        self,
        texts: List[str],
        show_progress: bool = True,
        normalize: bool = False
    ) -> np.ndarray:
        """
        Generate embeddings for a batch of texts.

        Args:
            texts: List of texts
            show_progress: Display a progress bar
            normalize: Normalize embeddings to unit length

        Returns:
            Embedding matrix as a NumPy array with shape (n_texts, embedding_dim)
        """
        self._load_model()
        
        if not texts:
            logger.warning("Empty text list provided")
            return np.array([])
        
        try:
            logger.info(f"Generating embeddings for {len(texts)} texts...")
            
            embeddings = self.model.encode(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=show_progress,
                convert_to_numpy=True,
                normalize_embeddings=normalize
            )
            
            logger.info(f"Generated embeddings: shape={embeddings.shape}")
            return embeddings
            
        except Exception as e:
            logger.error(f"Error generating batch embeddings: {e}")
            raise
    
    def get_embedding_dimension(self) -> int:
        """
        Get the embedding vector dimension.

        Returns:
            Embedding dimension
        """
        self._load_model()
        return self.model.get_sentence_embedding_dimension()
    
    def compute_similarity(
        self,
        text1: str,
        text2: str,
        metric: str = "cosine"
    ) -> float:
        """
        Compute similarity between two texts.

        Args:
            text1: First text
            text2: Second text
            metric: 'cosine' or 'euclidean'

        Returns:
            Similarity score
        """
        emb1 = self.embed(text1)
        emb2 = self.embed(text2)
        
        if metric == "cosine":
            # Cosine similarity
            similarity = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
        elif metric == "euclidean":
            # Euclidean distance converted to a similarity score
            distance = np.linalg.norm(emb1 - emb2)
            similarity = 1 / (1 + distance)
        else:
            raise ValueError(f"Unknown metric: {metric}")
        
        return float(similarity)
    
    def find_most_similar(
        self,
        query: str,
        candidates: List[str],
        top_k: int = 5
    ) -> List[tuple]:
        """
        Find the top-k texts most similar to the query.

        Args:
            query: Query text
            candidates: List of candidate texts
            top_k: Number of results

        Returns:
            List of (index, text, similarity_score)
        """
        # Generate embeddings
        query_emb = self.embed(query)
        candidate_embs = self.embed_batch(candidates, show_progress=False)
        
        # Compute similarities
        similarities = []
        for i, cand_emb in enumerate(candidate_embs):
            sim = np.dot(query_emb, cand_emb) / (
                np.linalg.norm(query_emb) * np.linalg.norm(cand_emb)
            )
            similarities.append((i, candidates[i], float(sim)))
        
        # Sort by similarity
        similarities.sort(key=lambda x: x[2], reverse=True)
        
        return similarities[:top_k]


class OpenAIEmbedder:
    """
    OpenAI embeddings alternative.
    Requires the OPENAI_API_KEY environment variable.
    """
    
    def __init__(
        self,
        model_name: str = "text-embedding-ada-002",
        api_key: Optional[str] = None
    ):
        """
        Initialize the OpenAI embedder.

        Args:
            model_name: OpenAI embedding model name
            api_key: OpenAI API key (optional; reads from the environment if omitted)
        """
        self.model_name = model_name
        self.api_key = api_key
        self.client = None
        
        logger.info(f"OpenAIEmbedder initialized (model={model_name})")
    
    def _load_client(self):
        """Lazily load the OpenAI client."""
        if self.client is None:
            try:
                import openai
                import os
                
                api_key = self.api_key or os.getenv("OPENAI_API_KEY")
                if not api_key:
                    raise ValueError("OPENAI_API_KEY not found")
                
                self.client = openai.OpenAI(api_key=api_key)
                logger.info("OpenAI client loaded")
            except Exception as e:
                logger.error(f"Error loading OpenAI client: {e}")
                raise
    
    def embed(self, text: str) -> np.ndarray:
        """Generate an embedding for a single text."""
        self._load_client()
        
        try:
            response = self.client.embeddings.create(
                input=text,
                model=self.model_name
            )
            embedding = np.array(response.data[0].embedding)
            return embedding
        except Exception as e:
            logger.error(f"Error generating OpenAI embedding: {e}")
            raise
    
    def embed_batch(
        self,
        texts: List[str],
        show_progress: bool = True
    ) -> np.ndarray:
        """Generate embeddings for a batch of texts."""
        self._load_client()
        
        if not texts:
            return np.array([])
        
        try:
            logger.info(f"Generating OpenAI embeddings for {len(texts)} texts...")
            
            # OpenAI API has limits, so split into smaller batches
            batch_size = 100
            all_embeddings = []
            
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i+batch_size]
                
                response = self.client.embeddings.create(
                    input=batch,
                    model=self.model_name
                )
                
                batch_embeddings = [np.array(item.embedding) for item in response.data]
                all_embeddings.extend(batch_embeddings)
                
                if show_progress:
                    logger.info(f"  Progress: {min(i + batch_size, len(texts))}/{len(texts)}")
            
            embeddings = np.array(all_embeddings)
            logger.info(f"Generated embeddings: shape={embeddings.shape}")
            return embeddings
            
        except Exception as e:
            logger.error(f"Error generating OpenAI batch embeddings: {e}")
            raise
    
    def get_embedding_dimension(self) -> int:
        """Get the embedding dimension."""
        # Ada-002 has 1536 dimensions
        if "ada-002" in self.model_name:
            return 1536
        else:
            # Generate a test embedding to determine the dimension
            test_emb = self.embed("test")
            return len(test_emb)


if __name__ == "__main__":
    # Test TextEmbedder
    print("Testing TextEmbedder...")
    
    # Initialize
    embedder = TextEmbedder()
    
    # Test single embedding
    text = "ChromaDB là một vector database mạnh mẽ"
    embedding = embedder.embed(text)
    print(f"\nSingle embedding:")
    print(f"  Text: {text}")
    print(f"  Embedding shape: {embedding.shape}")
    print(f"  Embedding dimension: {embedder.get_embedding_dimension()}")
    print(f"  First 5 values: {embedding[:5]}")
    
    # Test batch embeddings
    texts = [
        "ChromaDB là vector database",
        "Python là ngôn ngữ lập trình",
        "Machine learning rất thú vị",
        "RAG là Retrieval-Augmented Generation"
    ]
    
    embeddings = embedder.embed_batch(texts, show_progress=True)
    print(f"\nBatch embeddings:")
    print(f"  Number of texts: {len(texts)}")
    print(f"  Embeddings shape: {embeddings.shape}")
    
    # Test similarity
    text1 = "ChromaDB là vector database"
    text2 = "Vector database rất hữu ích"
    text3 = "Python là ngôn ngữ lập trình"
    
    sim_12 = embedder.compute_similarity(text1, text2)
    sim_13 = embedder.compute_similarity(text1, text3)
    
    print(f"\nSimilarity scores:")
    print(f"  '{text1}' vs '{text2}': {sim_12:.3f}")
    print(f"  '{text1}' vs '{text3}': {sim_13:.3f}")
    
    # Test find most similar
    query = "Tôi muốn tìm hiểu về vector database"
    candidates = [
        "ChromaDB là một vector database",
        "Python là ngôn ngữ lập trình phổ biến",
        "Vector database giúp lưu trữ embeddings",
        "Machine learning cần nhiều dữ liệu",
        "RAG sử dụng vector database để retrieve"
    ]
    
    results = embedder.find_most_similar(query, candidates, top_k=3)
    
    print(f"\nMost similar to: '{query}'")
    for i, (idx, text, score) in enumerate(results, 1):
        print(f"  {i}. [{score:.3f}] {text}")
