"""
Advanced ingestion pipeline demo.
Showcases production-grade features:
- Batch loading
- Advanced cleaning
- Semantic chunking
- Medical document processing
"""
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from config.config import Config
from src.ingestion.data_pipeline import DataIngestionPipeline
from src.ingestion.text_cleaner import TextCleaner, MedicalTextCleaner
from src.ingestion.semantic_chunker import SemanticChunker
from src.retrieval.rag_retriever import RAGRetriever


def demo_text_cleaning():
    """Demo advanced text cleaning."""
    print("\n" + "="*60)
    print("DEMO: Advanced Text Cleaning")
    print("="*60)
    
    # Sample noisy medical text
    noisy_text = """
    BỆNH ÁN ĐIỆN TỬ          Page 1 of 5
    _______________________________________________
    
    Bệnh nhân: Nguyễn Văn A
    Email: patient@hospital.com
    Phone: 0912345678
    Website: https://hospital.com/records
    
    
    
    Chẩn đoán: Tăng huyết áp (I10.0)
    BP: 140/90 mmHg
    HR: 85 bpm
    
    
    Đơn thuốc:
    • Amlodipine 5mg
    • Aspirin 100mg
    
    
    _______________________________________________
    Trang 1
    """
    
    print("\nOriginal Text:")
    print(noisy_text)
    print(f"\nLength: {len(noisy_text)} characters")
    
    # Standard cleaning
    cleaner = TextCleaner()
    cleaned = cleaner.clean(noisy_text)
    
    print("\nCleaned Text (Standard):")
    print(cleaned)
    print(f"\nLength: {len(cleaned)} characters")
    
    # Medical cleaning
    medical_cleaner = MedicalTextCleaner()
    medical_cleaned = medical_cleaner.clean(noisy_text)
    
    print("\nCleaned Text (Medical):")
    print(medical_cleaned)
    
    # Anonymization
    anonymized = medical_cleaner.anonymize_pii(medical_cleaned)
    print("\nAnonymized Text:")
    print(anonymized)
    
    # Stats
    stats = cleaner.get_cleaning_stats(noisy_text, cleaned)
    print("\nCleaning Stats:")
    for key, value in stats.items():
        print(f"  {key}: {value}")


def demo_semantic_chunking():
    """Demo semantic chunking."""
    print("\n" + "="*60)
    print("DEMO: Semantic Chunking")
    print("="*60)
    
    # Sample structured document
    sample_doc = """
HƯỚNG DẪN ĐIỀU TRỊ TĂNG HUYẾT ÁP

1. GIỚI THIỆU

Tăng huyết áp là tình trạng huyết áp tăng cao kéo dài. Đây là một trong những yếu tố nguy cơ chính gây bệnh tim mạch, đột quỵ và suy thận.

Theo WHO, tăng huyết áp được định nghĩa khi huyết áp tâm thu ≥140 mmHg và/hoặc huyết áp tâm trương ≥90 mmHg.

2. CHẨN ĐOÁN

Chẩn đoán tăng huyết áp dựa trên:
- Đo huyết áp nhiều lần trong các lần khám khác nhau
- Loại trừ tăng huyết áp áo trắng
- Đánh giá tổn thương cơ quan đích

Các xét nghiệm cần làm:
- Điện tim
- Siêu âm tim
- Xét nghiệm máu (glucose, lipid, creatinine)
- Xét nghiệm nước tiểu

3. ĐIỀU TRỊ

3.1 Điều trị không dùng thuốc

Thay đổi lối sống là nền tảng của điều trị:
- Giảm cân nếu thừa cân
- Chế độ ăn DASH (giàu rau quả, ít muối)
- Tập thể dục đều đặn (30 phút/ngày, 5 ngày/tuần)
- Hạn chế rượu bia
- Bỏ thuốc lá

3.2 Điều trị bằng thuốc

Các nhóm thuốc hạ huyết áp chính:
1. Ức chế men chuyển (ACE inhibitors): Enalapril, Ramipril
2. Chẹn thụ thể angiotensin (ARBs): Losartan, Valsartan
3. Chẹn kênh canxi: Amlodipine, Nifedipine
4. Lợi tiểu: Hydrochlorothiazide, Furosemide
5. Chẹn beta: Bisoprolol, Metoprolol

Nguyên tắc điều trị:
- Bắt đầu với liều thấp
- Tăng liều dần dần
- Phối hợp nhiều thuốc nếu cần
- Theo dõi đáp ứng điều trị

4. THEO DÕI

Bệnh nhân cần được theo dõi định kỳ:
- Đo huyết áp tại nhà hàng ngày
- Khám bác sĩ mỗi 3-6 tháng
- Xét nghiệm máu, nước tiểu hàng năm
- Siêu âm tim mỗi 1-2 năm

Mục tiêu điều trị: Huyết áp <140/90 mmHg (hoặc <130/80 mmHg ở bệnh nhân đái tháo đường).
"""
    
    print(f"\nDocument length: {len(sample_doc)} characters")
    
    # Standard chunking
    print("\n--- Standard Chunking (by character count) ---")
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    standard_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )
    from langchain.schema import Document
    standard_chunks = standard_splitter.split_text(sample_doc)
    
    print(f"Created {len(standard_chunks)} chunks")
    for i, chunk in enumerate(standard_chunks[:2], 1):
        print(f"\nChunk {i} ({len(chunk)} chars):")
        print(chunk[:150] + "...")
    
    # Semantic chunking
    print("\n\n--- Semantic Chunking (structure-aware) ---")
    semantic_chunker = SemanticChunker(
        max_chunk_size=500,
        min_chunk_size=100,
        overlap_size=100,
        preserve_structure=True
    )
    
    semantic_chunks = semantic_chunker.chunk(
        sample_doc,
        metadata={"document_type": "medical_guideline"}
    )
    
    print(f"Created {len(semantic_chunks)} semantic chunks")
    for i, chunk in enumerate(semantic_chunks[:3], 1):
        print(f"\nChunk {i} ({chunk.chunk_type}, {len(chunk.text)} chars):")
        print(f"Section: {chunk.metadata.get('section', 'N/A')}")
        print(chunk.text[:150] + "...")


def demo_production_pipeline():
    """Demo the production-grade pipeline."""
    print("\n" + "="*60)
    print("DEMO: Production-Grade Pipeline")
    print("="*60)
    
    # Create sample medical records
    print("\nCreating sample medical records...")
    test_dir = Path("test_medical_records")
    test_dir.mkdir(exist_ok=True)
    
    # Sample records
    records = [
        {
            "filename": "patient_001.txt",
            "content": """
BỆNH ÁN: Nguyễn Văn A

Chẩn đoán: Tăng huyết áp độ 2
Triệu chứng: Đau đầu, chóng mặt, mệt mỏi
BP: 160/100 mmHg, HR: 88 bpm

Điều trị:
- Amlodipine 5mg x 1 viên/ngày
- Enalapril 10mg x 1 viên/ngày
- Theo dõi BP hàng ngày

Tái khám sau 2 tuần.
"""
        },
        {
            "filename": "patient_002.txt",
            "content": """
BỆNH ÁN: Trần Thị B

Chẩn đoán: Đái tháo đường type 2
Triệu chứng: Khát nước nhiều, tiểu nhiều, mệt mỏi
Glucose: 280 mg/dL, HbA1c: 9.2%

Điều trị:
- Metformin 500mg x 2 viên/ngày
- Chế độ ăn kiêng
- Tập thể dục 30 phút/ngày

Tái khám sau 1 tháng để đánh giá đáp ứng.
"""
        },
        {
            "filename": "patient_003.txt",
            "content": """
BỆNH ÁN: Lê Văn C

Chẩn đoán: Viêm phổi cộng đồng
Triệu chứng: Sốt cao, ho có đờm, khó thở
Temp: 39.5°C, RR: 28/phút, SpO2: 92%

Điều trị:
- Ceftriaxone 2g IV x 1 lần/ngày
- Azithromycin 500mg x 1 viên/ngày
- Paracetamol khi sốt
- Oxy 2L/phút

Nhập viện theo dõi 5-7 ngày.
"""
        }
    ]
    
    # Write files
    for record in records:
        with open(test_dir / record["filename"], "w", encoding="utf-8") as f:
            f.write(record["content"])
    
    print(f"Created {len(records)} sample records in {test_dir}")
    
    # Initialize production pipeline
    print("\nInitializing production pipeline...")
    pipeline = DataIngestionPipeline(
        use_batch_loader=True,
        use_advanced_cleaning=True,
        use_semantic_chunking=True,
        medical_mode=True,  # Medical-specific processing
        max_workers=2,
        batch_size=10
    )
    
    # Progress callback
    def progress(current, total):
        percent = (current / total) * 100
        print(f"  Progress: {current}/{total} ({percent:.1f}%)")
    
    # Ingest directory
    print("\nIngesting medical records...")
    num_chunks = pipeline.ingest_directory(
        str(test_dir),
        recursive=False,
        progress_callback=progress
    )
    
    print(f"\nIngested {num_chunks} chunks")
    
    # Test retrieval
    print("\nTesting retrieval...")
    retriever = RAGRetriever(top_k=3)
    
    queries = [
        "Bệnh nhân nào bị tăng huyết áp?",
        "Điều trị đái tháo đường như thế nào?",
        "Triệu chứng viêm phổi"
    ]
    
    for query in queries:
        print(f"\n{'─'*60}")
        print(f"Query: {query}")
        docs = retriever.retrieve(query, top_k=2)
        
        if docs:
            for i, doc in enumerate(docs, 1):
                print(f"\n[Result {i}] (Score: {doc['similarity_score']:.3f})")
                print(f"Source: {doc['metadata'].get('file_name', 'N/A')}")
                print(f"Text: {doc['text'][:150]}...")
    
    # Cleanup
    print("\n\nCleaning up...")
    import shutil
    shutil.rmtree(test_dir)
    print("Test files removed")


def main():
    """Main demo function."""
    print("\n" + "="*60)
    print("ADVANCED INGESTION PIPELINE DEMO")
    print("="*60)
    
    # Setup
    Config.create_directories()
    
    # Menu
    while True:
        print("\nDEMO MENU:")
        print("  1. Text Cleaning Demo")
        print("  2. Semantic Chunking Demo")
        print("  3. Production Pipeline Demo (Full)")
        print("  4. Run All Demos")
        print("  0. Exit")
        
        choice = input("\nSelect option (0-4): ").strip()
        
        if choice == "1":
            demo_text_cleaning()
        elif choice == "2":
            demo_semantic_chunking()
        elif choice == "3":
            demo_production_pipeline()
        elif choice == "4":
            demo_text_cleaning()
            demo_semantic_chunking()
            demo_production_pipeline()
        elif choice == "0":
            print("\nGoodbye!")
            break
        else:
            print("\nInvalid option. Please try again.")


if __name__ == "__main__":
    main()
