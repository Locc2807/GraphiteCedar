"""
Configuration Management Module
Manages all application settings.
"""
import os
from pathlib import Path


def _load_env_file(env_path: Path) -> None:
    """Load key-value pairs from a .env file into the process environment."""
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


# Load environment variables
_load_env_file(Path(__file__).resolve().parent.parent / ".env")

class Config:
    """Centralized configuration class."""
    
    # Project Paths
    BASE_DIR = Path(__file__).parent.parent
    DATA_DIR = BASE_DIR / "data"
    RAW_DATA_DIR = DATA_DIR / "raw"
    PROCESSED_DATA_DIR = DATA_DIR / "processed"
    VECTORDB_DIR = BASE_DIR / "vectordb"
    
    # ChromaDB Configuration
    CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", str(VECTORDB_DIR / "chroma_data"))
    COLLECTION_NAME = os.getenv("COLLECTION_NAME", "company_knowledge_base")
    
    # Embedding Configuration
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    
    # Data Processing Configuration
    CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 1000))
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 200))
    
    # Retrieval Configuration
    TOP_K_RESULTS = int(os.getenv("TOP_K_RESULTS", 5))
    SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", 0.7))
    
    @classmethod
    def create_directories(cls):
        """Create required directories if they do not already exist."""
        directories = [
            cls.RAW_DATA_DIR,
            cls.PROCESSED_DATA_DIR,
            cls.VECTORDB_DIR
        ]
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
        print("Created required directories")
    
    @classmethod
    def validate_config(cls):
        """Validate the configuration."""
        if cls.EMBEDDING_MODEL == "openai" and not cls.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY is required when using OpenAI embeddings")
        print("Configuration is valid")

if __name__ == "__main__":
    Config.create_directories()
    Config.validate_config()
    print(f"Base Directory: {Config.BASE_DIR}")
    print(f"ChromaDB Path: {Config.CHROMA_DB_PATH}")
    print(f"Collection Name: {Config.COLLECTION_NAME}")
