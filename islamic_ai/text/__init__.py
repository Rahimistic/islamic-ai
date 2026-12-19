"""Text processing, normalization, language detection, and reference parsing."""

from .normalize import (
    detect_language,
    detect_subject_hints,
    extract_hadith_references,
    extract_quran_references,
    normalize_arabic_for_search,
    normalize_for_search,
    normalize_urdu_for_search,
    sha256_text,
)

__all__ = [
    "detect_language",
    "detect_subject_hints",
    "extract_hadith_references",
    "extract_quran_references",
    "normalize_arabic_for_search",
    "normalize_for_search",
    "normalize_urdu_for_search",
    "sha256_text",
]
