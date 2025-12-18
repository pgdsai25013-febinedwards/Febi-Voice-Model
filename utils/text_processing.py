"""
Text processing utilities for voice cloning.

This module handles:
- Text normalization (numbers, abbreviations)
- Phonemization (optional, for better pronunciation)
- Text cleaning
"""

import re
import inflect
import logging
from typing import List, Optional

logger = logging.getLogger(__name__)

# Initialize inflect engine for number conversion
_inflect = inflect.engine()


def expand_numbers(text: str) -> str:
    """
    Convert numbers in text to words.
    
    Example: "I have 3 cats" -> "I have three cats"
    
    Args:
        text: Input text
    
    Returns:
        Text with numbers expanded to words
    """
    # Pattern to match numbers (including decimals)
    pattern = r'\d+\.?\d*'
    
    def _replace_number(match):
        num_str = match.group(0)
        try:
            if '.' in num_str:
                # Decimal number
                return _inflect.number_to_words(num_str)
            else:
                # Integer
                return _inflect.number_to_words(int(num_str))
        except:
            return num_str
    
    return re.sub(pattern, _replace_number, text)


def expand_abbreviations(text: str) -> str:
    """
    Expand common abbreviations.
    
    Args:
        text: Input text
    
    Returns:
        Text with abbreviations expanded
    """
    abbreviations = {
        'Dr.': 'Doctor',
        'Mr.': 'Mister',
        'Mrs.': 'Missus',
        'Ms.': 'Miss',
        'Prof.': 'Professor',
        'vs.': 'versus',
        'etc.': 'et cetera',
        'e.g.': 'for example',
        'i.e.': 'that is',
        'a.m.': 'A M',
        'p.m.': 'P M',
        'U.S.': 'United States',
        'U.K.': 'United Kingdom',
    }
    
    text = text.strip()
    for abbr, expansion in abbreviations.items():
        # Use word boundaries to avoid partial matches
        pattern = r'\b' + re.escape(abbr) + r'\b'
        text = re.sub(pattern, expansion, text, flags=re.IGNORECASE)
    
    return text


def clean_text(text: str) -> str:
    """
    Clean and normalize text.
    
    - Removes extra whitespace
    - Normalizes unicode characters
    - Removes special control characters
    
    Args:
        text: Input text
    
    Returns:
        Cleaned text
    """
    # Normalize unicode
    import unidecode
    text = unidecode.unidecode(text)
    
    # Remove control characters (but keep newlines and tabs)
    text = re.sub(r'[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f-\x84\x86-\x9f]', '', text)
    
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Strip
    text = text.strip()
    
    return text


def normalize_text(text: str, expand_numbers_flag: bool = True, 
                   expand_abbreviations_flag: bool = True) -> str:
    """
    Complete text normalization pipeline.
    
    Args:
        text: Input text
        expand_numbers_flag: Whether to expand numbers to words
        expand_abbreviations_flag: Whether to expand abbreviations
    
    Returns:
        Normalized text
    """
    # Clean text
    text = clean_text(text)
    
    # Expand abbreviations
    if expand_abbreviations_flag:
        text = expand_abbreviations(text)
    
    # Expand numbers
    if expand_numbers_flag:
        text = expand_numbers(text)
    
    logger.debug(f"Normalized text: {text}")
    
    return text


def split_long_text(text: str, max_length: int = 200) -> List[str]:
    """
    Split long text into shorter segments.
    
    Splits at sentence boundaries when possible.
    
    Args:
        text: Input text
        max_length: Maximum length of each segment
    
    Returns:
        List of text segments
    """
    if len(text) <= max_length:
        return [text]
    
    # Try to split at sentence boundaries
    sentences = re.split(r'([.!?]+\s+)', text)
    
    segments = []
    current_segment = ""
    
    for i in range(0, len(sentences), 2):
        sentence = sentences[i] + (sentences[i+1] if i+1 < len(sentences) else "")
        
        if len(current_segment) + len(sentence) <= max_length:
            current_segment += sentence
        else:
            if current_segment:
                segments.append(current_segment.strip())
            current_segment = sentence
    
    if current_segment:
        segments.append(current_segment.strip())
    
    return segments


def validate_text(text: str) -> bool:
    """
    Validate that text is suitable for TTS.
    
    Args:
        text: Input text
    
    Returns:
        True if text is valid, False otherwise
    """
    if not text or not text.strip():
        return False
    
    # Check for minimum length
    if len(text.strip()) < 2:
        return False
    
    # Check for excessive special characters (likely not natural text)
    special_char_ratio = len(re.findall(r'[^\w\s]', text)) / len(text) if text else 0
    if special_char_ratio > 0.5:
        logger.warning(f"High special character ratio: {special_char_ratio:.2f}")
        return False
    
    return True

