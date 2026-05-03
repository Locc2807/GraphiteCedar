"""
Document Loader Module
Loads and processes different document types.
"""
import os
from pathlib import Path
from typing import List, Dict, Optional
import logging

# Document loaders
from langchain.document_loaders import (
    TextLoader,
    PyPDFLoader,
    Docx2txtLoader,
    CSVLoader
)
from langchain.text_splitter import RecursiveCharacterTextSplitter

from config.config import Config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DocumentLoader:
    """
    Loads and processes documents from multiple sources.
    Supports: TXT, PDF, DOCX, CSV.
    """
    
    SUPPORTED_EXTENSIONS = {
        '.txt': TextLoader,
        '.pdf': PyPDFLoader,
        '.docx': Docx2txtLoader,
        '.csv': CSVLoader
    }
    
    def __init__(self, chunk_size: int = None, chunk_overlap: int = None):
        """
        Initialize the DocumentLoader.

        Args:
            chunk_size: Chunk size (defaults to config)
            chunk_overlap: Chunk overlap (defaults to config)
        """
        self.chunk_size = chunk_size or Config.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or Config.CHUNK_OVERLAP
        
        # Text splitter used to split documents into chunks
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        
        logger.info(
            f"DocumentLoader initialized (chunk_size={self.chunk_size}, overlap={self.chunk_overlap})"
        )
    
    def load_file(self, file_path: str) -> List[Dict]:
        """
        Load a file and return a list of chunks.

        Args:
            file_path: File path

        Returns:
            List of dictionaries containing text and metadata
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File does not exist: {file_path}")
        
        extension = file_path.suffix.lower()
        
        if extension not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file format: {extension}")
        
        try:
            # Select the appropriate loader
            loader_class = self.SUPPORTED_EXTENSIONS[extension]
            loader = loader_class(str(file_path))
            
            # Load document
            documents = loader.load()
            
            # Split into chunks
            chunks = self.text_splitter.split_documents(documents)
            
            # Convert to the standard format
            processed_chunks = []
            for i, chunk in enumerate(chunks):
                processed_chunks.append({
                    "text": chunk.page_content,
                    "metadata": {
                        "source": str(file_path),
                        "chunk_id": i,
                        "file_type": extension,
                        **chunk.metadata
                    }
                })
            
            logger.info(f"Loaded {len(processed_chunks)} chunks from {file_path.name}")
            return processed_chunks
            
        except Exception as e:
            logger.error(f"Error loading file {file_path}: {e}")
            raise
    
    def load_directory(self, directory_path: str, recursive: bool = True) -> List[Dict]:
        """
        Load all files in a directory.

        Args:
            directory_path: Directory path
            recursive: Whether to include subdirectories recursively

        Returns:
            List of all chunks from all files
        """
        directory_path = Path(directory_path)
        
        if not directory_path.exists():
            raise FileNotFoundError(f"Directory does not exist: {directory_path}")
        
        all_chunks = []
        
        # Find all files
        if recursive:
            files = [f for f in directory_path.rglob("*") if f.is_file()]
        else:
            files = [f for f in directory_path.glob("*") if f.is_file()]
        
        # Keep only supported files
        supported_files = [
            f for f in files 
            if f.suffix.lower() in self.SUPPORTED_EXTENSIONS
        ]
        
        logger.info(f"Found {len(supported_files)} supported files in {directory_path}")
        
        # Load each file
        for file_path in supported_files:
            try:
                chunks = self.load_file(str(file_path))
                all_chunks.extend(chunks)
            except Exception as e:
                logger.warning(f"Skipping {file_path.name}: {e}")
                continue
        
            logger.info(f"Total loaded: {len(all_chunks)} chunks from {len(supported_files)} files")
        return all_chunks
    
    def load_text(self, text: str, metadata: Optional[Dict] = None) -> List[Dict]:
        """
        Load text directly, without reading from a file.

        Args:
            text: Text content
            metadata: Metadata for the text

        Returns:
            List of chunks
        """
        from langchain.schema import Document
        
        # Create a document object
        doc = Document(page_content=text, metadata=metadata or {})
        
        # Split into chunks
        chunks = self.text_splitter.split_documents([doc])
        
        # Convert to the standard format
        processed_chunks = []
        for i, chunk in enumerate(chunks):
            processed_chunks.append({
                "text": chunk.page_content,
                "metadata": {
                    "chunk_id": i,
                    "source": "direct_text",
                    **chunk.metadata
                }
            })
        
        logger.info(f"Processed text into {len(processed_chunks)} chunks")
        return processed_chunks


if __name__ == "__main__":
    # Test DocumentLoader
    print("Testing DocumentLoader...")
    
    loader = DocumentLoader()
    
    # Test with direct text
    test_text = """
    ChromaDB là một vector database được thiết kế đặc biệt cho AI applications.
    Nó hỗ trợ embedding, similarity search, và persistent storage.
    
    ChromaDB rất phù hợp cho các ứng dụng RAG (Retrieval-Augmented Generation).
    Bạn có thể sử dụng nó với LangChain để xây dựng chatbot thông minh.
    """
    
    chunks = loader.load_text(test_text, metadata={"topic": "chromadb"})
    
    print(f"\nLoaded {len(chunks)} chunks:")
    for i, chunk in enumerate(chunks):
        print(f"\nChunk {i}:")
        print(f"Text: {chunk['text'][:100]}...")
        print(f"Metadata: {chunk['metadata']}")
