"""
Advanced Text Cleaning Module
Deep text cleaning utilities, especially for medical and healthcare documents.
"""
import re
import unicodedata
from typing import List, Dict, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TextCleaner:
    """
    Advanced text cleaning with the following capabilities:
    - Normalize Unicode and whitespace
    - Remove noise such as headers, footers, and page numbers
    - Handle special characters
    - Preserve medical terms and abbreviations
    - Optionally remove PII (Personally Identifiable Information)
    """
    
    def __init__(
        self,
        remove_urls: bool = True,
        remove_emails: bool = True,
        remove_phone_numbers: bool = False,  # Be careful with medical records
        normalize_whitespace: bool = True,
        preserve_medical_terms: bool = True,
        remove_special_chars: bool = False  # Keep these for medical symbols
    ):
        """
        Initialize the TextCleaner.

        Args:
            remove_urls: Remove URLs
            remove_emails: Remove email addresses
            remove_phone_numbers: Remove phone numbers (use carefully with medical data)
            normalize_whitespace: Normalize whitespace
            preserve_medical_terms: Preserve medical terms
            remove_special_chars: Remove special characters (not recommended for medical text)
        """
        self.remove_urls = remove_urls
        self.remove_emails = remove_emails
        self.remove_phone_numbers = remove_phone_numbers
        self.normalize_whitespace = normalize_whitespace
        self.preserve_medical_terms = preserve_medical_terms
        self.remove_special_chars = remove_special_chars
        
        # Medical term patterns (English and Vietnamese)
        self.medical_patterns = [
            r'\b(?:Dr\.|BS\.|ThS\.|PGS\.|GS\.)\s*\w+',  # Titles
            r'\b(?:mg|ml|mcg|IU|mmHg|bpm)\b',  # Units
            r'\b\d+/\d+\b',  # Blood pressure, dates
            r'\b[A-Z]\d+\.\d+\b',  # ICD codes
        ]
        
        logger.info("TextCleaner initialized")
    
    def clean(self, text: str) -> str:
        """
        Main cleaning function applying all cleaning steps.

        Args:
            text: Raw text

        Returns:
            Cleaned text
        """
        if not text or not isinstance(text, str):
            return ""
        
        # Step 1: Normalize Unicode
        text = self._normalize_unicode(text)
        
        # Step 2: Remove URLs
        if self.remove_urls:
            text = self._remove_urls(text)
        
        # Step 3: Remove email addresses
        if self.remove_emails:
            text = self._remove_emails(text)
        
        # Step 4: Remove phone numbers (optional)
        if self.remove_phone_numbers:
            text = self._remove_phone_numbers(text)
        
        # Step 5: Remove common noise
        text = self._remove_noise(text)
        
        # Step 6: Normalize whitespace
        if self.normalize_whitespace:
            text = self._normalize_whitespace(text)
        
        # Step 7: Remove special characters (optional)
        if self.remove_special_chars and not self.preserve_medical_terms:
            text = self._remove_special_chars(text)
        
        return text.strip()
    
    def _normalize_unicode(self, text: str) -> str:
        """Normalize Unicode (NFD -> NFC)."""
        # Normalize to NFC (Canonical Composition)
        text = unicodedata.normalize('NFC', text)
        
        # Remove zero-width characters
        text = re.sub(r'[\u200b-\u200d\ufeff]', '', text)
        
        return text
    
    def _remove_urls(self, text: str) -> str:
        """Remove URLs."""
        # HTTP/HTTPS URLs
        text = re.sub(r'https?://\S+', '', text)
        # www URLs
        text = re.sub(r'www\.\S+', '', text)
        return text
    
    def _remove_emails(self, text: str) -> str:
        """Remove email addresses."""
        text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '[EMAIL]', text)
        return text
    
    def _remove_phone_numbers(self, text: str) -> str:
        """Remove phone numbers (Vietnamese and international formats)."""
        # Vietnamese phone numbers
        text = re.sub(r'\b0\d{9,10}\b', '[PHONE]', text)
        # International format
        text = re.sub(r'\+\d{1,3}[\s-]?\d{9,10}', '[PHONE]', text)
        # Format with parentheses
        text = re.sub(r'\(\d{3}\)\s*\d{3}[-\s]?\d{4}', '[PHONE]', text)
        return text
    
    def _remove_noise(self, text: str) -> str:
        """Remove common noise from documents."""
        # Page numbers
        text = re.sub(r'\bPage\s+\d+\b', '', text, flags=re.IGNORECASE)
        text = re.sub(r'\bTrang\s+\d+\b', '', text, flags=re.IGNORECASE)
        
        # Headers/Footers patterns
        text = re.sub(r'^[-=_]{3,}$', '', text, flags=re.MULTILINE)
        
        # Multiple dots/dashes
        text = re.sub(r'\.{3,}', '...', text)
        text = re.sub(r'-{3,}', '---', text)
        
        # Bullet points normalization
        text = re.sub(r'^[\s]*[•●○■□▪▫–—]\s*', '- ', text, flags=re.MULTILINE)
        
        return text
    
    def _normalize_whitespace(self, text: str) -> str:
        """Normalize whitespace."""
        # Replace multiple spaces with single space
        text = re.sub(r' +', ' ', text)
        
        # Replace multiple newlines with double newline
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        # Remove spaces at start/end of lines
        text = re.sub(r'^\s+|\s+$', '', text, flags=re.MULTILINE)
        
        # Remove tabs
        text = text.replace('\t', ' ')
        
        return text
    
    def _remove_special_chars(self, text: str) -> str:
        """Remove special characters while keeping letters, numbers, and basic punctuation."""
        # Keep: letters, numbers, basic punctuation, Vietnamese characters
        text = re.sub(r'[^\w\s.,!?;:()\-\'"áàảãạăắằẳẵặâấầẩẫậéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờởỡợúùủũụưứừửữựýỳỷỹỵđ]', '', text, flags=re.IGNORECASE)
        return text
    
    def clean_batch(self, texts: List[str], show_progress: bool = True) -> List[str]:
        """
        Clean a batch of texts.

        Args:
            texts: List of texts to clean
            show_progress: Display progress

        Returns:
            List of cleaned texts
        """
        cleaned_texts = []
        
        if show_progress:
            from tqdm import tqdm
            texts = tqdm(texts, desc="Cleaning texts")
        
        for text in texts:
            cleaned_texts.append(self.clean(text))
        
        logger.info(f"Cleaned {len(cleaned_texts)} texts")
        return cleaned_texts
    
    def get_cleaning_stats(self, original: str, cleaned: str) -> Dict:
        """
        Get statistics about the cleaning process.

        Args:
            original: Original text
            cleaned: Cleaned text

        Returns:
            Dictionary containing stats
        """
        return {
            "original_length": len(original),
            "cleaned_length": len(cleaned),
            "reduction_percent": round((1 - len(cleaned) / len(original)) * 100, 2) if len(original) > 0 else 0,
            "original_words": len(original.split()),
            "cleaned_words": len(cleaned.split()),
            "lines_removed": original.count('\n') - cleaned.count('\n')
        }


class MedicalTextCleaner(TextCleaner):
    """
    Specialized cleaner for medical and healthcare documents.
    Extends TextCleaner with medical-specific logic.
    """
    
    def __init__(self):
        super().__init__(
            remove_urls=True,
            remove_emails=True,
            remove_phone_numbers=False,  # Keep phone numbers in medical records
            normalize_whitespace=True,
            preserve_medical_terms=True,
            remove_special_chars=False  # Keep medical symbols
        )
        
        # Medical-specific patterns to preserve
        self.preserve_patterns = [
            r'\b(?:BP|HR|RR|SpO2|Temp):\s*[\d/]+',  # Vital signs
            r'\b\d+\s*(?:mg|ml|mcg|IU|mmHg|bpm)\b',  # Measurements
            r'\b[A-Z]\d{2}\.\d{1,2}\b',  # ICD-10 codes
        ]
        
        logger.info("MedicalTextCleaner initialized")
    
    def clean(self, text: str) -> str:
        """Override the clean method with medical-specific logic."""
        # Preserve medical patterns
        preserved = {}
        for i, pattern in enumerate(self.preserve_patterns):
            matches = re.findall(pattern, text)
            for j, match in enumerate(matches):
                placeholder = f"__MEDICAL_{i}_{j}__"
                preserved[placeholder] = match
                text = text.replace(match, placeholder, 1)
        
        # Apply standard cleaning
        text = super().clean(text)
        
        # Restore preserved patterns
        for placeholder, original in preserved.items():
            text = text.replace(placeholder, original)
        
        return text
    
    def anonymize_pii(self, text: str) -> str:
        """
        Anonymize PII in medical records.
        Warning: This is only basic anonymization and is not sufficient for HIPAA compliance.
        """
        # Replace names (basic pattern)
        text = re.sub(r'\bBệnh nhân:\s*[A-ZÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÈÉẺẼẸÊẾỀỂỄỆ][a-zàáảãạăắằẳẵặâấầẩẫậèéẻẽẹêếềểễệ]+(?:\s+[A-ZÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÈÉẺẼẸÊẾỀỂỄỆ][a-zàáảãạăắằẳẵặâấầẩẫậèéẻẽẹêếềểễệ]+)*', 'Bệnh nhân: [TÊN]', text)
        
        # Replace dates of birth
        text = re.sub(r'\b\d{1,2}/\d{1,2}/\d{4}\b', '[NGÀY SINH]', text)
        
        # Replace ID numbers
        text = re.sub(r'\b\d{9,12}\b', '[ID]', text)
        
        return text


if __name__ == "__main__":
    # Test TextCleaner
    print("Testing TextCleaner...")
    
    # Test with medical text
    sample_text = """
    BỆNH ÁN ĐIỆN TỬ
    
    Bệnh nhân: Nguyễn Văn A
    Ngày sinh: 15/03/1980
    Số điện thoại: 0912345678
    Email: patient@example.com
    
    Chẩn đoán: Tăng huyết áp (I10.0)
    
    Triệu chứng:
    - BP: 140/90 mmHg
    - HR: 85 bpm
    - Temp: 37.2°C
    
    Đơn thuốc:
    1. Amlodipine 5mg - 1 viên/ngày
    2. Aspirin 100mg - 1 viên/ngày
    
    Website: https://hospital.com
    
    
    
    Trang 1 của 3
    _______________________________________________
    """
    
    # Standard cleaner
    cleaner = TextCleaner()
    cleaned = cleaner.clean(sample_text)
    
    print("\nOriginal Text:")
    print(sample_text)
    
    print("\nCleaned Text:")
    print(cleaned)
    
    # Stats
    stats = cleaner.get_cleaning_stats(sample_text, cleaned)
    print(f"\nCleaning Stats:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    # Medical cleaner with anonymization
    print("\n\nTesting MedicalTextCleaner with Anonymization...")
    medical_cleaner = MedicalTextCleaner()
    cleaned_medical = medical_cleaner.clean(sample_text)
    anonymized = medical_cleaner.anonymize_pii(cleaned_medical)
    
    print("\nAnonymized Text:")
    print(anonymized)
