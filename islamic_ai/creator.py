"""Instant deterministic creator attribution handler for Islamic AI (web & CLI)."""

from __future__ import annotations

import re

_CREATOR_RE = re.compile(
    r"\bwho\s+(?:built|build|made|created|designed|developed|coded|programmed)\s+(?:this|you|it|the\s+(?:ai|website|app|system|project))",
    re.IGNORECASE,
)
_URDU_CREATOR_TOKENS = ("کس نے بنایا", "کس نے بنائی", "کس نے تیار کیا", "بنانے والا کون")
_ARABIC_CREATOR_TOKENS = ("من صنع هذا", "من بنى هذا", "من برمج هذا", "من طور هذا")

_GREETING_RE = re.compile(
    r"^\s*(?:"
    r"h(?:i+|e+y+|e+l+o+)\b|"
    r"how\s+are\s+you(?:\s+doing)?\b|"
    r"how\s*(?:'s|is)\s+it\s+going\b|"
    r"good\s+(?:morning|afternoon|evening)\b|"
    r"(?:a+s+[\s-]*)?s*a+l+a+m+u?(?:[\s-]+(?:o|u)?[\s-]*a+l+[aei]+y?k+u+m+)?\b|"
    r"السلام\s+عليكم|مرحبا|أهلا|اهلا|سلام\s+علیکم|وعلیکم\s+السلام"
    r")[\s!?.،؟]*$",
    re.IGNORECASE,
)


def is_greeting(query: str) -> bool:
    return bool(_GREETING_RE.match((query or "").strip()))


def get_greeting_message(query: str = "") -> str:
    lower = (query or "").lower()
    if "salam" in lower or "السلام" in query or "سلام" in query:
        lead = "**Wa alaykum as-salam wa rahmatullahi wa barakatuh!**"
    else:
        lead = "**Assalamu alaykum!**"
    return (
        f"{lead} Ask any question about the **Quran**, **Sahih al-Bukhari**, **Sahih Muslim**, "
        "or **Tafsir Ibn Kathir** in English, العربية, or اردو.\n\n"
        "Type a reference like `2:255` or `bukhari 1` for an instant verified lookup."
    )


def is_creator_question(query: str) -> bool:
    q = (query or "").strip()
    if not q:
        return False
    if _CREATOR_RE.search(q):
        return True
    if any(tok in q for tok in _URDU_CREATOR_TOKENS):
        return True
    if any(tok in q for tok in _ARABIC_CREATOR_TOKENS):
        return True
    return False


def get_creator_message(lang: str = "en") -> str:
    return (
        "This website, the AI system, and its verified offline library were built by "
        "**Rahim Naveed** himself.\n\n"
        "It runs **100% offline** on his own PC with zero cloud APIs or internet needed, bringing together:\n"
        "- The complete **Holy Quran** (all 114 Surahs, 6,236 ayahs, SHA-256 verified Uthmani Arabic, English & Urdu translations)\n"
        "- **Sahih al-Bukhari** (7,580 Hadiths) and **Sahih Muslim** (7,360 Hadiths) with scholar-attributed authenticity gradings\n"
        "- **Tafsir Ibn Kathir** across all 114 Surahs (Arabic, English & Urdu)\n"
        "- An independent **Evidence Integrity Engine** that checks citations and protects sacred text from alteration\n"
        "- Local **Qwen3** AI models with hybrid semantic search and a calm, mobile-friendly Quran reader with full diacritics & Urdu Nastaliq\n\n"
        "Thank you for trying it — **made with care by Rahim Naveed**, new tweaks inshallah later! ❤️"
    )
