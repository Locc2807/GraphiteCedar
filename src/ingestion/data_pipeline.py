"""
Data Ingestion Pipeline Module - production grade.
End-to-end pipeline for processing data and ingesting it into ChromaDB.
Includes batch loading, advanced cleaning, and semantic chunking.
"""
import logging
from typing import List, Dict, Optional, Callable
from pathlib import Path
import time

from src.vectordb.chroma_client import ChromaDBClient
from src.ingestion.document_loader import DocumentLoader
from src.ingestion.batch_loader import BatchDocumentLoader
from src.ingestion.text_cleaner import TextCleaner, MedicalTextCleaner
from src.ingestion.semantic_chunker import SemanticChunker
from config.config import Config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataIngestionPipeline:
    """
    Production-grade pipeline with:
    1. Batch loading for large file sets
    2. Advanced text cleaning
    3. Semantic chunking
    4. Parallel processing
    5. Progress tracking
    """
    
    def __init__(
        self,
        chroma_client: Optional[ChromaDBClient] = None,
        use_batch_loader: bool = True,
        use_advanced_cleaning: bool = True,
        use_semantic_chunking: bool = True,
        medical_mode: bool = False,
        max_workers: int = 4,
        batch_size: int = 100
    ):
        """
        Initialize the pipeline.

        Args:
            chroma_client: ChromaDB client (created automatically if omitted)
            use_batch_loader: Use the batch loader for large-scale processing
            use_advanced_cleaning: Use advanced text cleaning
            use_semantic_chunking: Use semantic chunking
            medical_mode: Enable medical-specific cleaning
            max_workers: Number of worker threads for parallel processing
            batch_size: Batch size used during processing
        """
        self.chroma_client = chroma_client or ChromaDBClient()
        self.use_batch_loader = use_batch_loader
        self.use_advanced_cleaning = use_advanced_cleaning
        self.use_semantic_chunking = use_semantic_chunking
        self.medical_mode = medical_mode
        
        # Initialize components
        if use_batch_loader:
            self.batch_loader = BatchDocumentLoader(
                max_workers=max_workers,
                batch_size=batch_size
            )
        else:
            self.document_loader = DocumentLoader()
        
        if use_advanced_cleaning:
            if medical_mode:
                self.text_cleaner = MedicalTextCleaner()
            else:
                self.text_cleaner = TextCleaner()
        
        if use_semantic_chunking:
            self.semantic_chunker = SemanticChunker(
                max_chunk_size=Config.CHUNK_SIZE,
                overlap_size=Config.CHUNK_OVERLAP
            )
        
        # Create the collection
        self.chroma_client.create_collection()
        
        # Stats
        self.stats = {
            'total_documents': 0,
            'total_chunks': 0,
            'processing_time': 0.0
        }
        
        logger.info(
            "DataIngestionPipeline initialized "
            f"(batch={use_batch_loader}, cleaning={use_advanced_cleaning}, "
            f"semantic={use_semantic_chunking}, medical={medical_mode})"
        )
    
    def ingest_file(self, file_path: str) -> int:
        """
        Ingest a single file into ChromaDB.

        Args:
            file_path: File path

        Returns:
            Number of ingested chunks
        """
        logger.info(f"Ingesting file: {file_path}")
        
        # Load and chunk the file
        chunks = self.document_loader.load_file(file_path)
        
        if not chunks:
            logger.warning(f"No chunks extracted from {file_path}")
            return 0
        
        # Prepare data for ChromaDB
        documents = [chunk["text"] for chunk in chunks]
        metadatas = [chunk["metadata"] for chunk in chunks]
        ids = [f"{Path(file_path).stem}_chunk_{i}" for i in range(len(chunks))]
        
        # Add to ChromaDB
        self.chroma_client.add_documents(
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )
        
        logger.info(f"Ingested {len(chunks)} chunks from {file_path}")
        return len(chunks)
    
    def ingest_directory(
        self,
        directory_path: str,
        recursive: bool = True,
        file_pattern: Optional[str] = None,
        progress_callback: Optional[Callable] = None
    ) -> int:
        """
        Ingest all files in a directory into ChromaDB.
        Production-grade with batch processing and parallel execution.

        Args:
            directory_path: Directory path
            recursive: Whether to load recursively
            file_pattern: Pattern used to filter files (for example, "*.pdf")
            progress_callback: Callback function used to track progress

        Returns:
            Total number of ingested chunks
        """
        start_time = time.time()
        logger.info(f"Ingesting directory: {directory_path}")
        
        # Step 1: Load documents (batch or standard)
        if self.use_batch_loader:
            raw_documents = self.batch_loader.load_directory(
                directory_path,
                recursive=recursive,
                file_pattern=file_pattern,
                progress_callback=progress_callback
            )
        else:
            raw_documents = self.document_loader.load_directory(directory_path, recursive)
        
        if not raw_documents:
            logger.warning(f"No documents loaded from {directory_path}")
            return 0
        
        logger.info(f"Loaded {len(raw_documents)} raw documents")
        self.stats['total_documents'] = len(raw_documents)
        
        # Step 2: Clean text if enabled
        if self.use_advanced_cleaning:
            logger.info("Cleaning documents...")
            cleaned_documents = []
            for doc in raw_documents:
                cleaned_text = self.text_cleaner.clean(doc.get("text", ""))
                if cleaned_text:  # Skip empty documents
                    cleaned_documents.append({
                        "text": cleaned_text,
                        "metadata": doc.get("metadata", {})
                    })
            logger.info(f"Cleaned {len(cleaned_documents)} documents")
        else:
            cleaned_documents = raw_documents
        
        # Step 3: Chunk documents (semantic or standard)
        logger.info("Chunking documents...")
        all_chunks = []
        
        for doc in cleaned_documents:
            if self.use_semantic_chunking:
                # Semantic chunking
                chunks = self.semantic_chunker.chunk(
                    doc["text"],
                    metadata=doc.get("metadata", {})
                )
                chunk_dicts = self.semantic_chunker.chunk_to_dict(chunks)
                all_chunks.extend(chunk_dicts)
            else:
                # Standard chunking (from DocumentLoader)
                # Reuse the existing logic
                from langchain.text_splitter import RecursiveCharacterTextSplitter
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=Config.CHUNK_SIZE,
                    chunk_overlap=Config.CHUNK_OVERLAP
                )
                from langchain.schema import Document
                lang_doc = Document(page_content=doc["text"], metadata=doc.get("metadata", {}))
                chunks = splitter.split_documents([lang_doc])
                
                for i, chunk in enumerate(chunks):
                    all_chunks.append({
                        "text": chunk.page_content,
                        "metadata": {**chunk.metadata, "chunk_id": i}
                    })
        
        logger.info(f"Created {len(all_chunks)} chunks")
        self.stats['total_chunks'] = len(all_chunks)
        
        # Step 4: Ingest into ChromaDB (batch processing)
        logger.info("Ingesting into ChromaDB...")
        total_ingested = self._ingest_chunks_batch(all_chunks)
        
        # Update stats
        self.stats['processing_time'] = time.time() - start_time
        
        # Log summary
        self._log_pipeline_summary()
        
        return total_ingested
    
    def ingest_text(self, text: str, metadata: Optional[Dict] = None, doc_id: str = "custom_doc") -> int:
        """
        Ingest raw text directly into ChromaDB.

        Args:
            text: Text content
            metadata: Metadata for the text
            doc_id: Document ID prefix

        Returns:
            Number of ingested chunks
        """
        logger.info(f"Ingesting text (length: {len(text)} chars)")
        
        # Load and chunk the text
        chunks = self.document_loader.load_text(text, metadata)
        
        if not chunks:
            logger.warning("No chunks extracted from text")
            return 0
        
        # Prepare data for ChromaDB
        documents = [chunk["text"] for chunk in chunks]
        metadatas = [chunk["metadata"] for chunk in chunks]
        ids = [f"{doc_id}_chunk_{i}" for i in range(len(chunks))]
        
        # Add to ChromaDB
        self.chroma_client.add_documents(
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )
        
        logger.info(f"Ingested {len(chunks)} chunks from text")
        return len(chunks)
    
    def get_stats(self) -> Dict:
        """Get database statistics."""
        return self.chroma_client.get_collection_stats()
    
    def clear_database(self):
        """Delete all data in the collection."""
        logger.warning("Clearing database...")
        self.chroma_client.delete_collection()
        self.chroma_client.create_collection()
        logger.info("Database cleared")
    
    def _ingest_chunks_batch(self, chunks: List[Dict]) -> int:
        """
        Ingest chunks into ChromaDB using batch processing.

        Args:
            chunks: List of chunk dictionaries with text and metadata

        Returns:
            Number of ingested chunks
        """
        documents = [chunk["text"] for chunk in chunks]
        metadatas = [chunk["metadata"] for chunk in chunks]
        
        # Generate unique IDs
        ids = []
        for i, chunk in enumerate(chunks):
            source = chunk["metadata"].get("source", "unknown")
            source_name = Path(source).stem if source != "unknown" else "doc"
            chunk_id = chunk["metadata"].get("chunk_id", i)
            ids.append(f"{source_name}_chunk_{chunk_id}_{i}")
        
        # Batch processing
        batch_size = 100
        total_ingested = 0
        
        for i in range(0, len(documents), batch_size):
            batch_docs = documents[i:i+batch_size]
            batch_meta = metadatas[i:i+batch_size]
            batch_ids = ids[i:i+batch_size]
            
            self.chroma_client.add_documents(
                documents=batch_docs,
                metadatas=batch_meta,
                ids=batch_ids
            )
            total_ingested += len(batch_docs)
            logger.info(f"Progress: {total_ingested}/{len(documents)} chunks")
        
        logger.info(f"Ingested {total_ingested} chunks into ChromaDB")
        return total_ingested
    
    def _log_pipeline_summary(self):
        """Log the pipeline execution summary."""
        logger.info("\n" + "="*60)
        logger.info("PIPELINE EXECUTION SUMMARY")
        logger.info("="*60)
        logger.info(f"Total documents processed: {self.stats['total_documents']}")
        logger.info(f"Total chunks created: {self.stats['total_chunks']}")
        logger.info(f"Processing time: {self.stats['processing_time']:.2f}s")
        
        if self.stats['processing_time'] > 0:
            throughput = self.stats['total_documents'] / self.stats['processing_time']
            logger.info(f"Throughput: {throughput:.2f} docs/second")
        
        logger.info("="*60 + "\n")


if __name__ == "__main__":
    # Test DataIngestionPipeline
    print("Testing DataIngestionPipeline...")
    
    # Initialize the pipeline
    pipeline = DataIngestionPipeline()
    
    # Test ingest text
    sample_text = """
    ChromaDB là một vector database mạnh mẽ được thiết kế cho AI applications.
    Nó cung cấp các tính năng như embedding, similarity search, và persistent storage.
    
    Với ChromaDB, bạn có thể:
    - Lưu trữ và truy vấn embeddings hiệu quả
    - Tích hợp dễ dàng với LangChain
    - Xây dựng RAG applications nhanh chóng
    
    ChromaDB hỗ trợ cả local và client-server mode, phù hợp cho mọi quy mô dự án.
    """
    
    num_chunks = pipeline.ingest_text(
        text=sample_text,
        metadata={"source": "test", "topic": "chromadb"},
        doc_id="test_doc"
    )
    
    print(f"\nIngested {num_chunks} chunks")
    
    # Get stats
    stats = pipeline.get_stats()
    print(f"\nDatabase stats:")
    print(f"  - Collection: {stats['name']}")
    print(f"  - Total documents: {stats['count']}")
    print(f"  - Metadata: {stats['metadata']}")
