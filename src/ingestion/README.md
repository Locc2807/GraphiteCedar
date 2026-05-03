# Ingestion Modules - Independent Components

## Overview

Four independent modules that can be used separately or combined:

```
src/ingestion/
├── 1. batch_loader.py      → Load documents (PDF, DOCX, TXT)
├── 2. text_cleaner.py      → Clean text
├── 3. semantic_chunker.py  → Chunk documents
├── 4. embedder.py          → Generate embeddings
└── data_pipeline.py        → (Optional) Orchestrator
```

---

## Module 1: Batch Loader

**File:** `batch_loader.py`

**Purpose:** Load thousands of documents from files

**Input:** Directory path or list of file paths  
**Output:** List of raw documents (text + metadata)

### Standalone Usage

```python
from src.ingestion.batch_loader import BatchDocumentLoader

# Initialize
loader = BatchDocumentLoader(max_workers=4, batch_size=100)

# Load documents
documents = loader.load_directory(
    "path/to/documents/",
    recursive=True,
    file_pattern="*.pdf"
)

# Output format:
# [
#   {"text": "...", "metadata": {"source": "file1.pdf", ...}},
#   {"text": "...", "metadata": {"source": "file2.pdf", ...}},
# ]
```

---

## Module 2: Text Cleaner

**File:** `text_cleaner.py`

**Purpose:** Clean text

**Input:** Raw text  
**Output:** Cleaned text

### Standalone Usage

```python
from src.ingestion.text_cleaner import TextCleaner, MedicalTextCleaner

# Standard cleaner
cleaner = TextCleaner()
cleaned_text = cleaner.clean(raw_text)

# Medical cleaner
medical_cleaner = MedicalTextCleaner()
cleaned_text = medical_cleaner.clean(raw_text)

# Batch cleaning
cleaned_texts = cleaner.clean_batch([text1, text2, text3])
```

---

## Module 3: Semantic Chunker

**File:** `semantic_chunker.py`

**Purpose:** Split text into semantic chunks

**Input:** Cleaned text  
**Output:** List of chunks

### Standalone Usage

```python
from src.ingestion.semantic_chunker import SemanticChunker

# Initialize
chunker = SemanticChunker(
    max_chunk_size=1000,
    overlap_size=200
)

# Chunk text
chunks = chunker.chunk(text, metadata={"source": "doc1.pdf"})

# Convert to dict
chunk_dicts = chunker.chunk_to_dict(chunks)

# Output format:
# [
#   {"text": "chunk 1...", "metadata": {...}},
#   {"text": "chunk 2...", "metadata": {...}},
# ]
```

---

## Module 4: Embedder

**File:** `embedder.py`

**Purpose:** Generate embeddings for chunks

**Input:** List of chunks  
**Output:** List of embeddings

### Standalone Usage

```python
from src.ingestion.embedder import TextEmbedder

# Initialize
embedder = TextEmbedder(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Generate embeddings
embeddings = embedder.embed_batch(["text 1", "text 2", "text 3"])

# Output: numpy array hoặc list of vectors
```

---

## Combine All 4 Modules Manually

```python
from src.ingestion.batch_loader import BatchDocumentLoader
from src.ingestion.text_cleaner import MedicalTextCleaner
from src.ingestion.semantic_chunker import SemanticChunker
from src.ingestion.embedder import TextEmbedder

# Step 1: Load
loader = BatchDocumentLoader(max_workers=4)
documents = loader.load_directory("data/medical_records/")

# Step 2: Clean
cleaner = MedicalTextCleaner()
cleaned_docs = []
for doc in documents:
    cleaned_text = cleaner.clean(doc["text"])
    cleaned_docs.append({
        "text": cleaned_text,
        "metadata": doc["metadata"]
    })

# Step 3: Chunk
chunker = SemanticChunker(max_chunk_size=1000)
all_chunks = []
for doc in cleaned_docs:
    chunks = chunker.chunk(doc["text"], doc["metadata"])
    all_chunks.extend(chunker.chunk_to_dict(chunks))

# Step 4: Embed
embedder = TextEmbedder()
texts = [chunk["text"] for chunk in all_chunks]
embeddings = embedder.embed_batch(texts)

# Step 5: Store in ChromaDB
from src.vectordb.chroma_client import ChromaDBClient
client = ChromaDBClient()
client.create_collection()
client.add_documents(
    documents=texts,
    metadatas=[chunk["metadata"] for chunk in all_chunks],
    ids=[f"chunk_{i}" for i in range(len(texts))]
)
```

---

## Use Cases

### Use Case 1: Load Documents Only

```python
loader = BatchDocumentLoader()
docs = loader.load_directory("data/")
# Do something with the documents...
```

### Use Case 2: Clean Text Only

```python
cleaner = TextCleaner()
cleaned = cleaner.clean(noisy_text)
# Use the cleaned text...
```

### Use Case 3: Chunk Text Only

```python
chunker = SemanticChunker()
chunks = chunker.chunk(long_text)
# Use the chunks...
```

### Use Case 4: Generate Embeddings Only

```python
embedder = TextEmbedder()
embeddings = embedder.embed_batch(texts)
# Use the embeddings...
```

---

## Design Philosophy

**Separation of Concerns:**
- Each module has a single responsibility
- Modules do not depend on each other
- Easy to swap or replace
- Testable independently

**Flexibility:**
- Use modules individually or together
- Custom configuration for each module
- Easy to extend or modify

---

## Testing

```bash
# Test từng module
python src/ingestion/batch_loader.py
python src/ingestion/text_cleaner.py
python src/ingestion/semantic_chunker.py
python src/ingestion/embedder.py
```
