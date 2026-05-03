"""
Semantic Chunking Module
Splits documents into chunks based on semantic meaning rather than character count alone.
"""
import re
from typing import List, Dict, Optional, Tuple
import logging
from dataclasses import dataclass

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    """Data class for a single chunk."""
    text: str
    start_index: int
    end_index: int
    metadata: Dict
    chunk_type: str  # 'paragraph', 'section', 'list', etc.


class SemanticChunker:
    """
    Semantic-aware chunking with the following features:
    - Preserve paragraph boundaries
    - Preserve section structure
    - Preserve lists and tables
    - Smart overlap to retain context
    - Medical document structure awareness
    """
    
    def __init__(
        self,
        max_chunk_size: int = 1000,
        min_chunk_size: int = 100,
        overlap_size: int = 200,
        respect_sentence_boundary: bool = True,
        preserve_structure: bool = True
    ):
        """
        Initialize the SemanticChunker.

        Args:
            max_chunk_size: Maximum chunk size in characters
            min_chunk_size: Minimum chunk size
            overlap_size: Number of overlapping characters between chunks
            respect_sentence_boundary: Avoid splitting sentences
            preserve_structure: Preserve document structure (sections, lists)
        """
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size
        self.overlap_size = overlap_size
        self.respect_sentence_boundary = respect_sentence_boundary
        self.preserve_structure = preserve_structure
        
        # Sentence boundary patterns (English and Vietnamese)
        self.sentence_endings = r'[.!?]\s+'
        
        # Section header patterns
        self.section_patterns = [
            r'^#{1,6}\s+.+$',  # Markdown headers
            r'^[A-Z][A-ZÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÈÉẺẼẸÊẾỀỂỄỆ\s]+:$',  # ALL CAPS headers
            r'^\d+\.\s+[A-ZÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÈÉẺẼẸÊẾỀỂỄỆ]',  # Numbered sections
        ]
        
        logger.info(f"SemanticChunker initialized (max={max_chunk_size}, overlap={overlap_size})")
    
    def chunk(self, text: str, metadata: Optional[Dict] = None) -> List[Chunk]:
        """
        Main chunking function.

        Args:
            text: Text to chunk
            metadata: Document metadata

        Returns:
            List of Chunk objects
        """
        if not text:
            return []
        
        metadata = metadata or {}
        
        # Step 1: Detect document structure
        structure = self._detect_structure(text)
        
        # Step 2: Split by structure when preserve_structure=True
        if self.preserve_structure and structure['has_sections']:
            chunks = self._chunk_by_structure(text, structure, metadata)
        else:
            chunks = self._chunk_by_semantic(text, metadata)
        
        logger.info(f"Created {len(chunks)} semantic chunks")
        return chunks
    
    def _detect_structure(self, text: str) -> Dict:
        """
        Detect the structure of the document.

        Returns:
            Dictionary containing structure information
        """
        structure = {
            'has_sections': False,
            'has_lists': False,
            'has_tables': False,
            'sections': [],
            'lists': [],
        }
        
        lines = text.split('\n')
        
        # Detect sections
        for i, line in enumerate(lines):
            for pattern in self.section_patterns:
                if re.match(pattern, line.strip()):
                    structure['has_sections'] = True
                    structure['sections'].append({
                        'line_num': i,
                        'title': line.strip()
                    })
                    break
        
        # Detect lists
        list_pattern = r'^\s*[-•●○]\s+'
        numbered_list_pattern = r'^\s*\d+[\.)]\s+'
        
        for i, line in enumerate(lines):
            if re.match(list_pattern, line) or re.match(numbered_list_pattern, line):
                structure['has_lists'] = True
                structure['lists'].append(i)
        
        return structure
    
    def _chunk_by_structure(self, text: str, structure: Dict, metadata: Dict) -> List[Chunk]:
        """Chunk based on document structure (sections, paragraphs)."""
        chunks = []
        lines = text.split('\n')
        
        # If sections are present, chunk by section
        if structure['sections']:
            section_boundaries = [s['line_num'] for s in structure['sections']]
            section_boundaries.append(len(lines))  # End boundary
            
            for i in range(len(section_boundaries) - 1):
                start_line = section_boundaries[i]
                end_line = section_boundaries[i + 1]
                
                section_text = '\n'.join(lines[start_line:end_line])
                section_title = structure['sections'][i]['title'] if i < len(structure['sections']) else ""
                
                # If a section is too large, split it further
                if len(section_text) > self.max_chunk_size:
                    sub_chunks = self._chunk_by_semantic(
                        section_text,
                        {**metadata, 'section': section_title}
                    )
                    chunks.extend(sub_chunks)
                else:
                    chunk = Chunk(
                        text=section_text.strip(),
                        start_index=0,
                        end_index=len(section_text),
                        metadata={**metadata, 'section': section_title},
                        chunk_type='section'
                    )
                    chunks.append(chunk)
        else:
            # No sections detected, chunk by paragraphs
            chunks = self._chunk_by_semantic(text, metadata)
        
        return chunks
    
    def _chunk_by_semantic(self, text: str, metadata: Dict) -> List[Chunk]:
        """Chunk based on semantic boundaries (paragraphs, sentences)."""
        chunks = []
        
        # Split into paragraphs first
        paragraphs = self._split_paragraphs(text)
        
        current_chunk = ""
        current_start = 0
        
        for para in paragraphs:
            # If a single paragraph is already too large
            if len(para) > self.max_chunk_size:
                # Save the current chunk if present
                if current_chunk:
                    chunks.append(Chunk(
                        text=current_chunk.strip(),
                        start_index=current_start,
                        end_index=current_start + len(current_chunk),
                        metadata=metadata.copy(),
                        chunk_type='paragraph'
                    ))
                    current_chunk = ""
                
                # Split the large paragraph into sentences
                sentence_chunks = self._chunk_large_paragraph(para, metadata)
                chunks.extend(sentence_chunks)
                current_start += len(para)
                
            # If adding this paragraph keeps the current chunk within limits
            elif len(current_chunk) + len(para) <= self.max_chunk_size:
                current_chunk += para + "\n\n"
            
            # If adding it would exceed the limit
            else:
                # Save the current chunk
                if current_chunk:
                    chunks.append(Chunk(
                        text=current_chunk.strip(),
                        start_index=current_start,
                        end_index=current_start + len(current_chunk),
                        metadata=metadata.copy(),
                        chunk_type='paragraph'
                    ))
                
                # Start a new chunk with overlap
                overlap_text = self._get_overlap(current_chunk)
                current_chunk = overlap_text + para + "\n\n"
                current_start += len(current_chunk) - len(overlap_text)
        
        # Save the final chunk
        if current_chunk and len(current_chunk.strip()) >= self.min_chunk_size:
            chunks.append(Chunk(
                text=current_chunk.strip(),
                start_index=current_start,
                end_index=current_start + len(current_chunk),
                metadata=metadata.copy(),
                chunk_type='paragraph'
            ))
        
        return chunks
    
    def _split_paragraphs(self, text: str) -> List[str]:
        """Split text into paragraphs."""
        # Split by double newlines
        paragraphs = re.split(r'\n\s*\n', text)
        # Filter empty paragraphs
        paragraphs = [p.strip() for p in paragraphs if p.strip()]
        return paragraphs
    
    def _chunk_large_paragraph(self, paragraph: str, metadata: Dict) -> List[Chunk]:
        """
        Split a large paragraph into smaller chunks by sentence.
        """
        chunks = []
        
        # Split into sentences
        sentences = self._split_sentences(paragraph)
        
        current_chunk = ""
        current_start = 0
        
        for sentence in sentences:
            if len(current_chunk) + len(sentence) <= self.max_chunk_size:
                current_chunk += sentence + " "
            else:
                # Save the current chunk
                if current_chunk:
                    chunks.append(Chunk(
                        text=current_chunk.strip(),
                        start_index=current_start,
                        end_index=current_start + len(current_chunk),
                        metadata=metadata.copy(),
                        chunk_type='sentence'
                    ))
                
                # Start a new chunk with overlap
                overlap_text = self._get_overlap(current_chunk)
                current_chunk = overlap_text + sentence + " "
                current_start += len(current_chunk) - len(overlap_text)
        
        # Save the final chunk
        if current_chunk and len(current_chunk.strip()) >= self.min_chunk_size:
            chunks.append(Chunk(
                text=current_chunk.strip(),
                start_index=current_start,
                end_index=current_start + len(current_chunk),
                metadata=metadata.copy(),
                chunk_type='sentence'
            ))
        
        return chunks
    
    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        # Split by sentence endings
        sentences = re.split(self.sentence_endings, text)
        # Filter empty sentences
        sentences = [s.strip() for s in sentences if s.strip()]
        return sentences
    
    def _get_overlap(self, text: str) -> str:
        """
        Get the overlap from the end of the text.
        Prefer complete sentences.
        """
        if len(text) <= self.overlap_size:
            return text
        
        # Take the last overlap_size characters
        overlap = text[-self.overlap_size:]
        
        # If sentence boundaries should be respected, find the nearest one
        if self.respect_sentence_boundary:
            # Find the nearest sentence ending
            match = re.search(self.sentence_endings, overlap)
            if match:
                overlap = overlap[match.end():]
        
        return overlap
    
    def chunk_to_dict(self, chunks: List[Chunk]) -> List[Dict]:
        """
        Convert Chunk objects to a dict format for ChromaDB.

        Returns:
            List of dictionaries in the format {text, metadata}
        """
        result = []
        for i, chunk in enumerate(chunks):
            result.append({
                "text": chunk.text,
                "metadata": {
                    **chunk.metadata,
                    "chunk_id": i,
                    "chunk_type": chunk.chunk_type,
                    "start_index": chunk.start_index,
                    "end_index": chunk.end_index,
                    "chunk_size": len(chunk.text)
                }
            })
        return result


if __name__ == "__main__":
    # Test SemanticChunker
    print("Testing SemanticChunker...")
    
    # Sample medical document
    sample_doc = """
BỆNH ÁN NỘI TRÚ

1. THÔNG TIN BỆNH NHÂN

Họ và tên: Nguyễn Văn A
Tuổi: 45
Giới tính: Nam
Địa chỉ: Hà Nội

2. TRIỆU CHỨNG LÂM SÀNG

Bệnh nhân nhập viện với các triệu chứng:
- Đau ngực trái, lan ra cánh tay trái
- Khó thở khi gắng sức
- Mệt mỏi, chóng mặt
- Huyết áp cao: 160/100 mmHg

Triệu chứng xuất hiện từ 3 ngày trước khi nhập viện. Bệnh nhân có tiền sử tăng huyết áp 5 năm, đang điều trị thuốc nhưng không đều.

3. CHẨN ĐOÁN

Chẩn đoán ban đầu:
- Tăng huyết áp độ 2 (I11.9)
- Nghi ngờ bệnh mạch vành

Các xét nghiệm đã thực hiện:
- Điện tim: ST chênh lên ở V1-V4
- Troponin: 0.8 ng/ml (tăng)
- Siêu âm tim: Giảm vận động vùng thành trước

4. ĐIỀU TRỊ

Phác đồ điều trị:
1. Aspirin 300mg - liều tải
2. Clopidogrel 300mg - liều tải
3. Atorvastatin 40mg/ngày
4. Bisoprolol 5mg/ngày
5. Ramipril 5mg/ngày

Theo dõi:
- Huyết áp mỗi 4 giờ
- Điện tim mỗi ngày
- Troponin sau 6 giờ

5. TIÊN LƯỢNG

Bệnh nhân đáp ứng tốt với điều trị. Triệu chứng đau ngực giảm sau 24 giờ. Huyết áp ổn định ở mức 130/80 mmHg.

Kế hoạch: Tiếp tục theo dõi 3-5 ngày, sau đó xuất viện với đơn thuốc duy trì.
"""
    
    # Test with different settings
    chunker = SemanticChunker(
        max_chunk_size=500,
        min_chunk_size=100,
        overlap_size=100,
        preserve_structure=True
    )
    
    chunks = chunker.chunk(sample_doc, metadata={"document_type": "medical_record"})
    
    print(f"\nCreated {len(chunks)} chunks:\n")
    
    for i, chunk in enumerate(chunks, 1):
        print(f"{'='*60}")
        print(f"Chunk {i} ({chunk.chunk_type}):")
        print(f"Size: {len(chunk.text)} characters")
        print(f"Metadata: {chunk.metadata}")
        print(f"\nText preview:")
        print(chunk.text[:200] + "..." if len(chunk.text) > 200 else chunk.text)
        print()
    
    # Convert to dict format
    chunk_dicts = chunker.chunk_to_dict(chunks)
    print(f"\nConverted to {len(chunk_dicts)} dict objects for ChromaDB")
