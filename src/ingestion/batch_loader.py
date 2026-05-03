"""
Batch Document Loader Module
Processes large document sets with batch processing, parallel execution, and progress tracking.
"""
import os
from pathlib import Path
from typing import List, Dict, Optional, Callable
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import time

from langchain.document_loaders import (
    TextLoader,
    PyPDFLoader,
    Docx2txtLoader,
    CSVLoader
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class LoadResult:
    """Result of loading a single file."""
    file_path: str
    success: bool
    num_pages: int = 0
    error: Optional[str] = None
    load_time: float = 0.0


class BatchDocumentLoader:
    """
    Batch loader for large-scale document processing.

    Features:
    - Parallel processing with ThreadPoolExecutor
    - Progress tracking
    - Error handling and retry logic
    - Memory-efficient batch processing
    - Support for multiple file formats
    """
    
    SUPPORTED_EXTENSIONS = {
        '.txt': TextLoader,
        '.pdf': PyPDFLoader,
        '.docx': Docx2txtLoader,
        '.csv': CSVLoader,
        '.doc': Docx2txtLoader,  # Requires additional setup
    }
    
    def __init__(
        self,
        max_workers: int = 4,
        batch_size: int = 100,
        retry_failed: bool = True,
        max_retries: int = 2,
        skip_errors: bool = True
    ):
        """
        Initialize the batch document loader.

        Args:
            max_workers: Number of worker threads for parallel processing
            batch_size: Number of files to process per batch
            retry_failed: Whether to retry failed files
            max_retries: Maximum retry attempts
            skip_errors: Skip failed files and continue processing
        """
        self.max_workers = max_workers
        self.batch_size = batch_size
        self.retry_failed = retry_failed
        self.max_retries = max_retries
        self.skip_errors = skip_errors
        
        self.stats = {
            'total_files': 0,
            'successful': 0,
            'failed': 0,
            'total_pages': 0,
            'total_time': 0.0
        }
        
        logger.info(
            f"BatchDocumentLoader initialized (workers={max_workers}, batch_size={batch_size})"
        )
    
    def load_directory(
        self,
        directory_path: str,
        recursive: bool = True,
        file_pattern: Optional[str] = None,
        progress_callback: Optional[Callable] = None
    ) -> List[Dict]:
        """
        Load all documents from a directory.

        Args:
            directory_path: Directory path
            recursive: Whether to scan subdirectories
            file_pattern: Pattern used to filter files (for example, "*.pdf")
            progress_callback: Callback function(current, total) used to track progress

        Returns:
            List of loaded documents
        """
        start_time = time.time()
        directory_path = Path(directory_path)
        
        if not directory_path.exists():
            raise FileNotFoundError(f"Directory does not exist: {directory_path}")
        
        # Find all supported files
        logger.info(f"Scanning directory: {directory_path}")
        file_paths = self._find_files(directory_path, recursive, file_pattern)
        
        if not file_paths:
            logger.warning(f"No files found in {directory_path}")
            return []
        
        logger.info(f"Found {len(file_paths)} files to process")
        self.stats['total_files'] = len(file_paths)
        
        # Load files with parallel processing
        all_documents = self._load_files_parallel(file_paths, progress_callback)
        
        # Update stats
        self.stats['total_time'] = time.time() - start_time
        
        # Log summary
        self._log_summary()
        
        return all_documents
    
    def load_files(
        self,
        file_paths: List[str],
        progress_callback: Optional[Callable] = None
    ) -> List[Dict]:
        """
        Load a list of files.

        Args:
            file_paths: List of file paths
            progress_callback: Callback used to track progress

        Returns:
            List of loaded documents
        """
        start_time = time.time()
        
        logger.info(f"Loading {len(file_paths)} files")
        self.stats['total_files'] = len(file_paths)
        
        # Load files
        all_documents = self._load_files_parallel(file_paths, progress_callback)
        
        # Update stats
        self.stats['total_time'] = time.time() - start_time
        
        # Log summary
        self._log_summary()
        
        return all_documents
    
    def _find_files(
        self,
        directory: Path,
        recursive: bool,
        file_pattern: Optional[str]
    ) -> List[Path]:
        """Find all supported files in a directory."""
        files = []
        
        # Get all files
        if recursive:
            all_files = directory.rglob("*")
        else:
            all_files = directory.glob("*")
        
        # Filter by extension and pattern
        for file_path in all_files:
            if not file_path.is_file():
                continue
            
            # Check extension
            if file_path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
                continue
            
            # Check pattern
            if file_pattern and not file_path.match(file_pattern):
                continue
            
            files.append(file_path)
        
        return files
    
    def _load_files_parallel(
        self,
        file_paths: List[Path],
        progress_callback: Optional[Callable]
    ) -> List[Dict]:
        """Load files with parallel processing."""
        all_documents = []
        failed_files = []
        
        # Process in batches
        for batch_start in range(0, len(file_paths), self.batch_size):
            batch_end = min(batch_start + self.batch_size, len(file_paths))
            batch_files = file_paths[batch_start:batch_end]
            
            logger.info(
                f"Processing batch {batch_start // self.batch_size + 1} ({len(batch_files)} files)"
            )
            
            # Parallel processing
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                # Submit tasks
                future_to_file = {
                    executor.submit(self._load_single_file, file_path): file_path
                    for file_path in batch_files
                }
                
                # Collect results
                for future in as_completed(future_to_file):
                    file_path = future_to_file[future]
                    
                    try:
                        result = future.result()
                        
                        if result.success:
                            # File loaded successfully
                            documents = self._load_file_content(file_path)
                            all_documents.extend(documents)
                            self.stats['successful'] += 1
                            self.stats['total_pages'] += result.num_pages
                        else:
                            # File loading failed
                            logger.warning(f"Failed to load {file_path}: {result.error}")
                            failed_files.append(file_path)
                            self.stats['failed'] += 1
                        
                        # Progress callback
                        if progress_callback:
                            progress_callback(
                                self.stats['successful'] + self.stats['failed'],
                                self.stats['total_files']
                            )
                    
                    except Exception as e:
                        logger.error(f"Error processing {file_path}: {e}")
                        failed_files.append(file_path)
                        self.stats['failed'] += 1
        
        # Retry failed files if needed
        if self.retry_failed and failed_files:
            logger.info(f"Retrying {len(failed_files)} failed files...")
            retry_docs = self._retry_failed_files(failed_files)
            all_documents.extend(retry_docs)
        
        return all_documents
    
    def _load_single_file(self, file_path: Path) -> LoadResult:
        """
        Load a file and return a validation result.
        Only checks whether the file can be loaded; it does not load content.
        """
        start_time = time.time()
        
        try:
            extension = file_path.suffix.lower()
            
            if extension not in self.SUPPORTED_EXTENSIONS:
                return LoadResult(
                    file_path=str(file_path),
                    success=False,
                    error=f"Unsupported extension: {extension}"
                )
            
            # Quick validation
            if not file_path.exists():
                return LoadResult(
                    file_path=str(file_path),
                    success=False,
                    error="File not found"
                )
            
            if file_path.stat().st_size == 0:
                return LoadResult(
                    file_path=str(file_path),
                    success=False,
                    error="Empty file"
                )
            
            # Estimate pages (for PDFs)
            num_pages = 1
            if extension == '.pdf':
                try:
                    import PyPDF2
                    with open(file_path, 'rb') as f:
                        pdf = PyPDF2.PdfReader(f)
                        num_pages = len(pdf.pages)
                except:
                    pass
            
            load_time = time.time() - start_time
            
            return LoadResult(
                file_path=str(file_path),
                success=True,
                num_pages=num_pages,
                load_time=load_time
            )
        
        except Exception as e:
            return LoadResult(
                file_path=str(file_path),
                success=False,
                error=str(e),
                load_time=time.time() - start_time
            )
    
    def _load_file_content(self, file_path: Path) -> List[Dict]:
        """Load the actual content of a file."""
        extension = file_path.suffix.lower()
        loader_class = self.SUPPORTED_EXTENSIONS[extension]
        
        try:
            loader = loader_class(str(file_path))
            documents = loader.load()
            
            # Convert to dict format
            result = []
            for doc in documents:
                result.append({
                    "text": doc.page_content,
                    "metadata": {
                        "source": str(file_path),
                        "file_name": file_path.name,
                        "file_type": extension,
                        **doc.metadata
                    }
                })
            
            return result
        
        except Exception as e:
            logger.error(f"Error loading content from {file_path}: {e}")
            return []
    
    def _retry_failed_files(self, failed_files: List[Path]) -> List[Dict]:
        """Retry loading failed files."""
        retry_docs = []
        
        for attempt in range(self.max_retries):
            logger.info(f"Retry attempt {attempt + 1}/{self.max_retries}")
            
            still_failed = []
            
            for file_path in failed_files:
                try:
                    documents = self._load_file_content(file_path)
                    if documents:
                        retry_docs.extend(documents)
                        self.stats['successful'] += 1
                        self.stats['failed'] -= 1
                    else:
                        still_failed.append(file_path)
                except:
                    still_failed.append(file_path)
            
            failed_files = still_failed
            
            if not failed_files:
                break
        
        return retry_docs
    
    def _log_summary(self):
        """Log summary statistics."""
        logger.info("\n" + "="*60)
        logger.info("BATCH LOADING SUMMARY")
        logger.info("="*60)
        logger.info(f"Total files: {self.stats['total_files']}")
        logger.info(f"Successful: {self.stats['successful']}")
        logger.info(f"Failed: {self.stats['failed']}")
        logger.info(f"Total pages: {self.stats['total_pages']}")
        logger.info(f"Total time: {self.stats['total_time']:.2f}s")
        
        if self.stats['total_files'] > 0:
            success_rate = (self.stats['successful'] / self.stats['total_files']) * 100
            logger.info(f"Success rate: {success_rate:.1f}%")
            
            if self.stats['total_time'] > 0:
                throughput = self.stats['successful'] / self.stats['total_time']
                logger.info(f"Throughput: {throughput:.2f} files/second")
        
        logger.info("="*60 + "\n")
    
    def get_stats(self) -> Dict:
        """Lấy statistics"""
        return self.stats.copy()


if __name__ == "__main__":
    # Test BatchDocumentLoader
    print("Testing BatchDocumentLoader...")
    
    # Create a test directory with sample files
    test_dir = Path("test_documents")
    test_dir.mkdir(exist_ok=True)
    
    # Create sample files
    for i in range(5):
        with open(test_dir / f"sample_{i}.txt", "w", encoding="utf-8") as f:
            f.write(f"This is sample document {i}\n" * 10)
    
    # Test the batch loader
    loader = BatchDocumentLoader(max_workers=2, batch_size=2)
    
    # Progress callback
    def progress(current, total):
        print(f"Progress: {current}/{total} ({current/total*100:.1f}%)")
    
    # Load documents
    documents = loader.load_directory(
        str(test_dir),
        recursive=False,
        progress_callback=progress
    )
    
    print(f"\nLoaded {len(documents)} documents")
    
    # Show stats
    stats = loader.get_stats()
    print(f"\nStats: {stats}")
    
    # Cleanup
    import shutil
    shutil.rmtree(test_dir)
    print("\nCleaned up test files")
