"""
Main application entry point.
Complete demo application for the ChromaDB RAG system.
"""
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from config.config import Config
from src.vectordb.chroma_client import ChromaDBClient
from src.ingestion.data_pipeline import DataIngestionPipeline
from src.retrieval.rag_retriever import RAGRetriever


def setup_environment():
    """Set up the initial environment."""
    print("Setting up the ChromaDB RAG system...")
    print("=" * 60)
    
    # Create required directories
    Config.create_directories()
    
    # Validate configuration
    Config.validate_config()
    
    print("\nEnvironment setup complete!")
    print("=" * 60)


def demo_ingestion():
    """Demo the data ingestion pipeline."""
    print("\nDEMO: Data Ingestion Pipeline")
    print("=" * 60)
    
    # Initialize the pipeline
    pipeline = DataIngestionPipeline()
    
    # Sample company data
    company_docs = [
        {
            "text": """
            Công ty ABC Tech được thành lập năm 2020, chuyên về phát triển giải pháp AI.
            Chúng tôi cung cấp các dịch vụ: Chatbot AI, RAG systems, và AI consulting.
            Văn phòng chính tại Hà Nội, với chi nhánh tại TP.HCM.
            """,
            "metadata": {"type": "company_info", "category": "general"}
        },
        {
            "text": """
            Sản phẩm chính của chúng tôi:
            1. SmartBot - Chatbot AI cho doanh nghiệp
            2. KnowledgeBase AI - Hệ thống quản lý tri thức thông minh
            3. DataInsight - Công cụ phân tích dữ liệu với AI
            
            Tất cả sản phẩm đều sử dụng công nghệ RAG và LLM tiên tiến.
            """,
            "metadata": {"type": "products", "category": "services"}
        },
        {
            "text": """
            Chính sách làm việc:
            - Làm việc hybrid: 3 ngày office, 2 ngày remote
            - Giờ làm việc linh hoạt: 8:00-17:00 hoặc 9:00-18:00
            - Nghỉ phép: 12 ngày/năm + các ngày lễ
            - Bảo hiểm đầy đủ theo quy định
            - Team building hàng quý
            """,
            "metadata": {"type": "hr_policy", "category": "internal"}
        },
        {
            "text": """
            Stack công nghệ chúng tôi sử dụng:
            - Backend: Python (FastAPI, Django), Node.js
            - AI/ML: LangChain, ChromaDB, OpenAI, Hugging Face
            - Frontend: React, Vue.js
            - Infrastructure: Docker, Kubernetes, AWS
            - Database: PostgreSQL, MongoDB, ChromaDB
            """,
            "metadata": {"type": "tech_stack", "category": "technical"}
        },
        {
            "text": """
            Quy trình phát triển sản phẩm:
            1. Discovery & Research (1-2 tuần)
            2. Design & Planning (1 tuần)
            3. Development (4-8 tuần)
            4. Testing & QA (1-2 tuần)
            5. Deployment & Monitoring (ongoing)
            
            Chúng tôi áp dụng Agile methodology với 2-week sprints.
            """,
            "metadata": {"type": "process", "category": "technical"}
        }
    ]
    
    # Ingest each document
    total_chunks = 0
    for i, doc in enumerate(company_docs, 1):
        num_chunks = pipeline.ingest_text(
            text=doc["text"],
            metadata=doc["metadata"],
            doc_id=f"company_doc_{i}"
        )
        total_chunks += num_chunks
        print(f"  Document {i}: {num_chunks} chunks")
    
    # Display stats
    stats = pipeline.get_stats()
    print("\nDatabase Statistics:")
    print(f"  - Collection: {stats['name']}")
    print(f"  - Total chunks: {stats['count']}")
    print(f"  - Metadata: {stats['metadata']}")
    
    print("\nIngestion complete!")
    print("=" * 60)


def demo_retrieval():
    """Demo RAG retrieval."""
    print("\nDEMO: RAG Retrieval")
    print("=" * 60)
    
    # Initialize the retriever
    retriever = RAGRetriever(top_k=3)
    
    # Test queries
    test_queries = [
        "Công ty có những sản phẩm gì?",
        "Chính sách làm việc như thế nào?",
        "Stack công nghệ nào được sử dụng?",
        "Quy trình phát triển sản phẩm"
    ]
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n{'─' * 60}")
        print(f"Query {i}: {query}")
        print(f"{'─' * 60}")
        
        # Retrieve documents
        docs = retriever.retrieve(query, top_k=2)
        
        if docs:
            for j, doc in enumerate(docs, 1):
                print(f"\n[Result {j}] (Similarity: {doc['similarity_score']:.3f})")
                print(f"Category: {doc['metadata'].get('category', 'N/A')}")
                print(f"Type: {doc['metadata'].get('type', 'N/A')}")
                print(f"Text: {doc['text'].strip()[:200]}...")
        else:
            print("  No relevant documents found")
    
    print("\n" + "=" * 60)
    print("Retrieval demo complete!")
    print("=" * 60)


def demo_rag_context():
    """Demo RAG context generation for an LLM."""
    print("\nDEMO: RAG Context for LLM")
    print("=" * 60)
    
    retriever = RAGRetriever()
    
    query = "Cho tôi biết về công ty và sản phẩm của các bạn"
    
    print(f"\nUser Query: {query}")
    print("\n" + "─" * 60)
    print("Generated context for the LLM:")
    print("─" * 60)
    
    context = retriever.retrieve_with_context(query, top_k=3)
    print(context)
    
    print("\n" + "─" * 60)
    print("This context will be inserted into the LLM prompt to generate a response.")
    print("=" * 60)


def interactive_mode():
    """Interactive query mode."""
    print("\nINTERACTIVE MODE")
    print("=" * 60)
    print("Enter your question (or type 'quit' to exit)")
    print("=" * 60)
    
    retriever = RAGRetriever()
    
    while True:
        query = input("\nYour question: ").strip()
        
        if query.lower() in ['quit', 'exit', 'q']:
            print("\nGoodbye!")
            break
        
        if not query:
            continue
        
        print("\nRetrieving relevant information...")
        docs = retriever.retrieve(query, top_k=3)
        
        if docs:
            print(f"\nFound {len(docs)} relevant documents:\n")
            for i, doc in enumerate(docs, 1):
                print(f"{'─' * 60}")
                print(f"[Document {i}] (Relevance: {doc['similarity_score']:.2%})")
                print(f"Category: {doc['metadata'].get('category', 'N/A')}")
                print(f"\n{doc['text'].strip()}\n")
        else:
            print("\nNo relevant information found.")


def main():
    """Main function."""
    print("\n" + "=" * 60)
    print("ChromaDB RAG System - Demo Application")
    print("=" * 60)
    
    # Setup environment
    setup_environment()
    
    # Menu
    while True:
        print("\nMENU:")
        print("  1. Demo Data Ingestion")
        print("  2. Demo Retrieval")
        print("  3. Demo RAG Context Generation")
        print("  4. Interactive Query Mode")
        print("  5. Run All Demos")
        print("  0. Exit")
        
        choice = input("\nSelect option (0-5): ").strip()
        
        if choice == "1":
            demo_ingestion()
        elif choice == "2":
            demo_retrieval()
        elif choice == "3":
            demo_rag_context()
        elif choice == "4":
            interactive_mode()
        elif choice == "5":
            demo_ingestion()
            demo_retrieval()
            demo_rag_context()
        elif choice == "0":
            print("\nGoodbye!")
            break
        else:
            print("\nInvalid option. Please try again.")


if __name__ == "__main__":
    main()
