"""
Independent modules demo.
Showcases four fully independent modules:
1. Batch Loader
2. Text Cleaner
3. Semantic Chunker
4. Embedder
"""
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from config.config import Config


def demo_module_1_loader():
    """Demo Module 1: Batch Loader (independent)."""
    print("\n" + "="*60)
    print("MODULE 1: BATCH LOADER (Independent)")
    print("="*60)
    
    from src.ingestion.batch_loader import BatchDocumentLoader
    
    # Create sample files
    print("\nCreating sample files...")
    test_dir = Path("test_loader")
    test_dir.mkdir(exist_ok=True)
    
    for i in range(3):
        with open(test_dir / f"document_{i}.txt", "w", encoding="utf-8") as f:
            f.write(f"""
Tài liệu số {i}

Đây là nội dung của tài liệu số {i}.
Tài liệu này chứa thông tin quan trọng về chủ đề {i}.

Phần 1: Giới thiệu
Lorem ipsum dolor sit amet, consectetur adipiscing elit.

Phần 2: Nội dung chính
Sed do eiusmod tempor incididunt ut labore et dolore magna aliqua.
""")
    
    print(f"Created {len(list(test_dir.glob('*.txt')))} sample files")
    
    # Use loader independently
    print("\nUsing BatchDocumentLoader...")
    loader = BatchDocumentLoader(max_workers=2, batch_size=2)
    
    def progress(current, total):
        print(f"  Loading: {current}/{total}")
    
    documents = loader.load_directory(
        str(test_dir),
        recursive=False,
        progress_callback=progress
    )
    
    print(f"\nLoaded {len(documents)} documents")
    print("\nSample document:")
    if documents:
        doc = documents[0]
        print(f"  Source: {doc['metadata']['source']}")
        print(f"  Text preview: {doc['text'][:100]}...")
    
    # Cleanup
    import shutil
    shutil.rmtree(test_dir)
    print("\nCleaned up test files")


def demo_module_2_cleaner():
    """Demo Module 2: Text Cleaner (independent)."""
    print("\n" + "="*60)
    print("MODULE 2: TEXT CLEANER (Independent)")
    print("="*60)
    
    from src.ingestion.text_cleaner import TextCleaner, MedicalTextCleaner
    
    # Sample noisy text
    noisy_text = """
    BỆNH ÁN ĐIỆN TỬ          Page 1 of 3
    _______________________________________________
    
    Bệnh nhân: Nguyễn Văn A
    Email: patient@hospital.com
    Phone: 0912345678
    
    
    
    Chẩn đoán: Tăng huyết áp (I10.0)
    BP: 140/90 mmHg
    HR: 85 bpm
    
    Website: https://hospital.com
    
    
    _______________________________________________
    """
    
    print("\nOriginal text:")
    print(noisy_text)
    print(f"Length: {len(noisy_text)} chars")
    
    # Use cleaner independently
    print("\nUsing TextCleaner (Standard)...")
    cleaner = TextCleaner()
    cleaned = cleaner.clean(noisy_text)
    
    print("\nCleaned text:")
    print(cleaned)
    print(f"Length: {len(cleaned)} chars")
    
    # Medical cleaner
    print("\nUsing MedicalTextCleaner...")
    medical_cleaner = MedicalTextCleaner()
    medical_cleaned = medical_cleaner.clean(noisy_text)
    
    print("\nMedical cleaned text:")
    print(medical_cleaned)
    
    # Stats
    stats = cleaner.get_cleaning_stats(noisy_text, cleaned)
    print("\nCleaning stats:")
    for key, value in stats.items():
        print(f"  {key}: {value}")


def demo_module_3_chunker():
    """Demo Module 3: Semantic Chunker (independent)."""
    print("\n" + "="*60)
    print("MODULE 3: SEMANTIC CHUNKER (Independent)")
    print("="*60)
    
    from src.ingestion.semantic_chunker import SemanticChunker
    
    # Sample long text
    long_text = """
HƯỚNG DẪN SỬ DỤNG CHROMADB

1. GIỚI THIỆU

ChromaDB là một vector database được thiết kế đặc biệt cho AI applications. Nó cung cấp các tính năng mạnh mẽ để lưu trữ và truy vấn embeddings.

ChromaDB hỗ trợ cả local mode và client-server mode, phù hợp cho mọi quy mô dự án từ prototype đến production.

2. CÀI ĐẶT

Để cài đặt ChromaDB, bạn chỉ cần chạy lệnh:
pip install chromadb

Sau khi cài đặt, bạn có thể import và sử dụng ngay:
import chromadb

3. SỬ DỤNG CƠ BẢN

Tạo client:
client = chromadb.Client()

Tạo collection:
collection = client.create_collection("my_collection")

Thêm documents:
collection.add(documents=["doc1", "doc2"], ids=["id1", "id2"])

Query:
results = collection.query(query_texts=["search query"], n_results=5)

4. TÍNH NĂNG NÂNG CAO

ChromaDB cung cấp nhiều tính năng nâng cao như:
- Persistent storage
- Metadata filtering
- Custom embedding functions
- Batch operations

Bạn có thể tùy chỉnh embedding function để sử dụng model riêng của mình.
"""
    
    print(f"\nOriginal text length: {len(long_text)} chars")
    
    # Use chunker independently
    print("\nUsing SemanticChunker...")
    chunker = SemanticChunker(
        max_chunk_size=300,
        min_chunk_size=50,
        overlap_size=50,
        preserve_structure=True
    )
    
    chunks = chunker.chunk(
        long_text,
        metadata={"source": "chromadb_guide.txt"}
    )
    
    print(f"\nCreated {len(chunks)} semantic chunks")
    
    # Show chunks
    for i, chunk in enumerate(chunks[:3], 1):
        print(f"\n{'─'*60}")
        print(f"Chunk {i} ({chunk.chunk_type}):")
        print(f"  Size: {len(chunk.text)} chars")
        print(f"  Section: {chunk.metadata.get('section', 'N/A')}")
        print(f"  Text: {chunk.text[:150]}...")
    
    # Convert to dict
    chunk_dicts = chunker.chunk_to_dict(chunks)
    print(f"\nConverted to {len(chunk_dicts)} dict objects")


def demo_module_4_embedder():
    """Demo Module 4: Embedder (independent)."""
    print("\n" + "="*60)
    print("MODULE 4: EMBEDDER (Independent)")
    print("="*60)
    
    from src.ingestion.embedder import TextEmbedder
    
    # Use embedder independently
    print("\nUsing TextEmbedder...")
    embedder = TextEmbedder()
    
    # Single embedding
    text = "ChromaDB là một vector database mạnh mẽ"
    embedding = embedder.embed(text)
    
    print("\nSingle embedding:")
    print(f"  Text: {text}")
    print(f"  Embedding shape: {embedding.shape}")
    print(f"  Dimension: {embedder.get_embedding_dimension()}")
    print(f"  First 5 values: {embedding[:5]}")
    
    # Batch embeddings
    texts = [
        "ChromaDB là vector database",
        "Python là ngôn ngữ lập trình",
        "Machine learning rất thú vị"
    ]
    
    print("\nGenerating batch embeddings...")
    embeddings = embedder.embed_batch(texts, show_progress=False)
    
    print("\nBatch embeddings:")
    print(f"  Number of texts: {len(texts)}")
    print(f"  Embeddings shape: {embeddings.shape}")
    
    # Similarity
    text1 = "ChromaDB là vector database"
    text2 = "Vector database rất hữu ích"
    
    similarity = embedder.compute_similarity(text1, text2)
    
    print("\nSimilarity:")
    print(f"  Text 1: {text1}")
    print(f"  Text 2: {text2}")
    print(f"  Similarity score: {similarity:.3f}")
    
    # Find most similar
    query = "Tôi muốn học về vector database"
    candidates = [
        "ChromaDB là một vector database",
        "Python là ngôn ngữ lập trình",
        "Vector database giúp lưu trữ embeddings",
        "Machine learning cần dữ liệu"
    ]
    
    results = embedder.find_most_similar(query, candidates, top_k=2)
    
    print(f"\nMost similar to: '{query}'")
    for i, (idx, text, score) in enumerate(results, 1):
        print(f"  {i}. [{score:.3f}] {text}")


def demo_combine_all_modules():
    """Demo: Combine the four modules manually."""
    print("\n" + "="*60)
    print("DEMO: COMBINE 4 MODULES (Manual)")
    print("="*60)
    
    from src.ingestion.batch_loader import BatchDocumentLoader
    from src.ingestion.text_cleaner import TextCleaner
    from src.ingestion.semantic_chunker import SemanticChunker
    from src.ingestion.embedder import TextEmbedder
    from src.vectordb.chroma_client import ChromaDBClient
    
    # Create sample files
    print("\nStep 0: Creating sample files...")
    test_dir = Path("test_combined")
    test_dir.mkdir(exist_ok=True)
    
    with open(test_dir / "doc1.txt", "w", encoding="utf-8") as f:
        f.write("""
ChromaDB Guide

ChromaDB là một vector database mạnh mẽ.
Nó hỗ trợ embedding và similarity search.
Rất phù hợp cho RAG applications.
""")
    
    with open(test_dir / "doc2.txt", "w", encoding="utf-8") as f:
        f.write("""
Python Programming

Python là ngôn ngữ lập trình phổ biến.
Nó được sử dụng rộng rãi trong AI và ML.
Python có syntax đơn giản và dễ học.
""")
    
    # Step 1: Load
    print("\nStep 1: Load documents (Module 1)")
    loader = BatchDocumentLoader(max_workers=2)
    documents = loader.load_directory(str(test_dir), recursive=False)
    print(f"  Loaded {len(documents)} documents")
    
    # Step 2: Clean
    print("\nStep 2: Clean text (Module 2)")
    cleaner = TextCleaner()
    cleaned_docs = []
    for doc in documents:
        cleaned_text = cleaner.clean(doc["text"])
        cleaned_docs.append({
            "text": cleaned_text,
            "metadata": doc["metadata"]
        })
    print(f"  Cleaned {len(cleaned_docs)} documents")
    
    # Step 3: Chunk
    print("\nStep 3: Chunk documents (Module 3)")
    chunker = SemanticChunker(max_chunk_size=200)
    all_chunks = []
    for doc in cleaned_docs:
        chunks = chunker.chunk(doc["text"], doc["metadata"])
        all_chunks.extend(chunker.chunk_to_dict(chunks))
    print(f"  Created {len(all_chunks)} chunks")
    
    # Step 4: Embed
    print("\nStep 4: Generate embeddings (Module 4)")
    embedder = TextEmbedder()
    texts = [chunk["text"] for chunk in all_chunks]
    embeddings = embedder.embed_batch(texts, show_progress=False)
    print(f"  Generated embeddings: shape={embeddings.shape}")
    
    # Step 5: Store to ChromaDB
    print("\nStep 5: Store to ChromaDB")
    client = ChromaDBClient()
    client.create_collection()
    client.add_documents(
        documents=texts,
        metadatas=[chunk["metadata"] for chunk in all_chunks],
        ids=[f"chunk_{i}" for i in range(len(texts))]
    )
    print(f"  Stored {len(texts)} chunks to ChromaDB")
    
    # Test query
    print("\nStep 6: Test query")
    results = client.query(
        query_texts=["vector database"],
        n_results=2
    )
    
    print("  Query: 'vector database'")
    print(f"  Found {len(results['documents'][0])} results:")
    for i, doc in enumerate(results['documents'][0], 1):
        print(f"    {i}. {doc[:80]}...")
    
    # Cleanup
    import shutil
    shutil.rmtree(test_dir)
    print("\nCleaned up test files")


def main():
    """Main demo function."""
    print("\n" + "="*60)
    print("INDEPENDENT MODULES DEMO")
    print("="*60)
    
    # Setup
    Config.create_directories()
    
    # Menu
    while True:
        print("\nDEMO MENU:")
        print("  1. Module 1: Batch Loader (independent)")
        print("  2. Module 2: Text Cleaner (independent)")
        print("  3. Module 3: Semantic Chunker (independent)")
        print("  4. Module 4: Embedder (independent)")
        print("  5. Combine 4 modules manually")
        print("  6. Run All Demos")
        print("  0. Exit")
        
        choice = input("\nSelect option (0-6): ").strip()
        
        if choice == "1":
            demo_module_1_loader()
        elif choice == "2":
            demo_module_2_cleaner()
        elif choice == "3":
            demo_module_3_chunker()
        elif choice == "4":
            demo_module_4_embedder()
        elif choice == "5":
            demo_combine_all_modules()
        elif choice == "6":
            demo_module_1_loader()
            demo_module_2_cleaner()
            demo_module_3_chunker()
            demo_module_4_embedder()
            demo_combine_all_modules()
        elif choice == "0":
            print("\nGoodbye!")
            break
        else:
            print("\nInvalid option. Please try again.")


if __name__ == "__main__":
    main()
