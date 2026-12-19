"""Shadow search normalizers for Arabic, Urdu, and English.

CRITICAL RULE:
These functions are ONLY for building shadow search indexes and matching queries.
Canonical Quranic Arabic and Hadith matn are NEVER modified by these functions.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata

from islamic_ai.models import Language, SourceCategory

# Arabic diacritics (harakat, tanwin, shadda, sukun, superscript alef, Quranic annotation marks)
_ARABIC_DIACRITICS_RE = re.compile(
    r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06DC\u06DF-\u06E8\u06EA-\u06ED]"
)
_TATWEEL_RE = re.compile(r"\u0640+")
_WHITESPACE_RE = re.compile(r"\s+")

# Urdu-specific characters not used in standard Arabic
_URDU_SPECIFIC_RE = re.compile(r"[\u0679\u067E\u0686\u0688\u0691\u0698\u06A9\u06AF\u06BA\u06BE\u06C1\u06C3\u06CC\u06D2]")
_ARABIC_SCRIPT_RE = re.compile(r"[\u0600-\u06FF]")
_LATIN_SCRIPT_RE = re.compile(r"[A-Za-z]")

# Quran reference patterns: "2:183", "Surah 2 Ayah 183", "Q:2:183", "سورة البقرة 183"
_QURAN_REF_RE = re.compile(
    r"(?:\b(?:quran|surah|sura|ayah|verse|q)\s*[:#]?\s*)?(\d{1,3})\s*:\s*(\d{1,3})\b",
    re.IGNORECASE,
)

# Hadith reference patterns: "Bukhari 1", "Sahih al-Bukhari #1", "Muslim 8", "H:bukhari:1"
_HADITH_REF_RE = re.compile(
    r"\b(?:sahih\s+(?:al-)?)?(bukhari|muslim|abudawud|abu\s+dawud|tirmidhi|nasai|ibn\s*majah)\s*[:#]?\s*(\d{1,5})\b",
    re.IGNORECASE,
)

# Common Roman Urdu Islamic vocabulary hints
_ROMAN_URDU_HINTS = {
    "kya", "hai", "hain", "mein", "aur", "ka", "ki", "ke", "namaz", "roza",
    "wuzu", "wudu", "hukm", "masla", "masail", "farz", "wajib", "sunnat",
    "jaiz", "najaiz", "bataiye", "batayein", "hadees", "quran", "tafsir",
}

_SUBJECT_KEYWORDS: dict[SourceCategory, tuple[str, ...]] = {
    SourceCategory.QURAN: ("quran", "surah", "ayah", "verse", "قرآن", "سورة", "آية", "آیت"),
    SourceCategory.HADITH: ("hadith", "hadees", "sunnah", "bukhari", "muslim", "narrated", "حديث", "حدیث", "بخاري", "مسلم"),
    SourceCategory.TAFSIR: ("tafsir", "tafseer", "exegesis", "meaning of verse", "تفسير", "تفسیر"),
    SourceCategory.FIQH: ("fiqh", "ruling", "halal", "haram", "wudu", "wuzu", "salah", "namaz", "zakat", "fasting", "roza", "madhhab", "hanafi", "shafi", "maliki", "hanbali", "فقه", "حكم", "مسئلہ", "فرض", "واجب"),
    SourceCategory.AQEEDAH: ("aqeedah", "aqidah", "creed", "tawhid", "iman", "faith", "attributes", "عقيدة", "عقیدہ", "توحيد", "ایمان"),
    SourceCategory.USUL_FIQH: ("usul", "qiyas", "ijma", "istihsan", "maslahah", "naskh", "أصول الفقه", "قياس", "إجماع"),
    SourceCategory.SEERAH: ("seerah", "sirah", "prophet", "badr", "uhud", "hijrah", "makkah", "madinah", "سيرة", "سیرت", "غزوة"),
    SourceCategory.HISTORY: ("caliph", "khilafah", "umayyad", "abbasid", "history", "تاريخ", "تاریخ", "خلافة"),
}


def sha256_text(text: str) -> str:
    """Compute canonical UTF-8 SHA-256 hex digest for integrity verification."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_arabic_for_search(text: str) -> str:
    """Normalize Arabic for shadow search indexing only (never for canonical display)."""
    if not text:
        return ""
    s = unicodedata.normalize("NFKC", text)
    s = _ARABIC_DIACRITICS_RE.sub("", s)
    s = _TATWEEL_RE.sub("", s)
    # Unify Alef variants (including Alef Wasla ٱ)
    s = re.sub(r"[\u0622\u0623\u0625\u0671]", "\u0627", s)
    # Unify Alef Maqsura -> Ya, Ta Marbuta -> Ha
    s = s.replace("\u0649", "\u064A").replace("\u0629", "\u0647")
    # Unify Hamza-on-Waw / Hamza-on-Ya for loose search
    s = s.replace("\u0624", "\u0648").replace("\u0626", "\u064A")
    return _WHITESPACE_RE.sub(" ", s).strip()


def normalize_urdu_for_search(text: str) -> str:
    """Normalize Urdu Perso-Arabic script for shadow search indexing only."""
    if not text:
        return ""
    s = unicodedata.normalize("NFKC", text)
    s = _ARABIC_DIACRITICS_RE.sub("", s)
    s = _TATWEEL_RE.sub("", s)
    # Remove Zero-Width Non-Joiner / Joiner for consistent FTS tokenization
    s = s.replace("\u200C", " ").replace("\u200D", "")
    # Unify Arabic Kaf/Ya/Ha to Urdu Keheh/Farsi Yeh/He Goal
    s = s.replace("\u0643", "\u06A9")  # ك -> ک
    s = s.replace("\u064A", "\u06CC").replace("\u0649", "\u06CC")  # ي/ى -> ی
    s = s.replace("\u06C0", "\u06C1").replace("\u06C3", "\u06C1").replace("\u0647", "\u06C1")
    s = re.sub(r"[\u0622\u0623\u0625\u0671]", "\u0627", s)
    return _WHITESPACE_RE.sub(" ", s).strip()


def normalize_for_search(text: str, lang: Language | str | None = None) -> str:
    """Produce a normalized shadow search string across Arabic, Urdu, and English."""
    if not text:
        return ""
    detected = Language(lang) if isinstance(lang, str) and lang in {"ar", "ur", "en", "mixed"} else (
        lang if isinstance(lang, Language) else detect_language(text)
    )
    if detected == Language.URDU:
        # Include both Urdu-normalized and Arabic-normalized forms if script is Arabic/Urdu
        return normalize_urdu_for_search(text).lower()
    if detected == Language.ARABIC:
        return normalize_arabic_for_search(text)
    # English or Mixed: normalize Arabic/Urdu fragments while lowercasing Latin
    s = normalize_arabic_for_search(text)
    return s.lower()


def detect_language(text: str) -> Language:
    """Lightweight, deterministic offline language detector for Arabic, Urdu, and English."""
    if not text or not text.strip():
        return Language.ENGLISH

    urdu_chars = len(_URDU_SPECIFIC_RE.findall(text))
    arabic_script_chars = len(_ARABIC_SCRIPT_RE.findall(text))
    latin_chars = len(_LATIN_SCRIPT_RE.findall(text))

    if arabic_script_chars > 0:
        if urdu_chars >= 1:
            return Language.URDU if latin_chars < arabic_script_chars else Language.MIXED
        return Language.ARABIC if latin_chars < arabic_script_chars else Language.MIXED

    # Check Roman Urdu tokens
    tokens = set(re.findall(r"[a-z]+", text.lower()))
    roman_urdu_hits = len(tokens & _ROMAN_URDU_HINTS)
    if roman_urdu_hits >= 2:
        return Language.URDU

    return Language.ENGLISH


def detect_subject_hints(text: str) -> list[SourceCategory]:
    """Identify likely Islamic subject areas to guide retrieval boosting."""
    lower = text.lower()
    norm_ar = normalize_arabic_for_search(text)
    hits: list[SourceCategory] = []
    for cat, keywords in _SUBJECT_KEYWORDS.items():
        if any(kw in lower or kw in norm_ar for kw in keywords):
            hits.append(cat)
    return hits


def extract_quran_references(text: str) -> list[tuple[int, int]]:
    """Extract (surah_no, ayah_no) pairs from a query or draft response."""
    refs: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for m in _QURAN_REF_RE.finditer(text):
        surah, ayah = int(m.group(1)), int(m.group(2))
        if 1 <= surah <= 114 and 1 <= ayah <= 286 and (surah, ayah) not in seen:
            seen.add((surah, ayah))
            refs.append((surah, ayah))
    return refs


def extract_hadith_references(text: str) -> list[tuple[str, str]]:
    """Extract (collection_slug, hadith_no) pairs from a query or draft response."""
    refs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for m in _HADITH_REF_RE.finditer(text):
        coll = re.sub(r"\s+", "", m.group(1).lower())
        num = m.group(2)
        if (coll, num) not in seen:
            seen.add((coll, num))
            refs.append((coll, num))
    return refs
