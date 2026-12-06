"""Lightweight language/script detection for the reply-language metric.

Native scripts are detected exactly from Unicode blocks. Latin-script text is
split into English vs Hinglish (romanised Hindi mixed with English) with a small
word list. This is a heuristic: it is good enough to catch a model replying in
English to a Tamil instruction, not a full language identifier.
"""

from __future__ import annotations

import re
from typing import Dict

LANGUAGES = ["english", "hinglish", "hindi", "punjabi", "tamil", "bengali"]

_SCRIPT_RANGES = {
    "hindi": (0x0900, 0x097F),     # Devanagari
    "bengali": (0x0980, 0x09FF),   # Bengali
    "punjabi": (0x0A00, 0x0A7F),   # Gurmukhi
    "tamil": (0x0B80, 0x0BFF),     # Tamil
}

# Frequent romanised-Hindi function words and verbs. Kept to words that are
# not also common English words.
_HINGLISH_WORDS = {
    "hai", "hain", "ho", "hoon", "hu", "kar", "karo", "karna", "karta", "kardo",
    "raha", "rahi", "rahe", "rakh", "rakho", "rakhna", "rakhdo", "utha", "uthao", "uthana",
    "lao", "le", "lo", "ke", "ki", "ka", "ko", "se", "mein", "par", "pe", "paas", "mujhe",
    "mera", "meri", "tum", "aap", "nahi", "nahin", "mat", "theek", "thik", "accha", "acha",
    "kya", "kaun", "kahan", "kidhar", "woh", "wo", "yeh", "ye", "isko", "usko", "wahan",
    "yahan", "bhaiya", "didi", "jaldi", "ruko", "chalo", "dena", "de", "dijiye", "kijiye",
    "zara", "bhi", "aur", "lekin", "abhi", "wala", "wali", "sakta", "sakti", "chahiye",
    "maaf", "kariye", "batao", "bataiye", "andar", "upar", "neeche", "saaf", "band", "khol",
    "ruk", "gaya", "gayi", "gaye", "ya", "kaunsa", "kaunsi", "uthaun", "chhod", "chhodo",
    "wahin", "dhyaan", "khatarnak", "phenk", "chaaku", "taraf", "zyada", "banega", "hoga",
    "karunga", "dunga", "deta", "leta", "rakhta", "jaata", "aata", "ruko", "thoda",
}

_WORD = re.compile(r"[a-zA-Z']+")


def script_counts(text: str) -> Dict[str, int]:
    counts = {k: 0 for k in _SCRIPT_RANGES}
    counts["latin"] = 0
    for ch in text:
        cp = ord(ch)
        if ("a" <= ch.lower() <= "z"):
            counts["latin"] += 1
            continue
        for lang, (lo, hi) in _SCRIPT_RANGES.items():
            if lo <= cp <= hi:
                counts[lang] += 1
                break
    return counts


def detect_language(text: str) -> str:
    """Return one of :data:`LANGUAGES` (or ``"unknown"`` for empty text)."""
    if not text or not text.strip():
        return "unknown"
    counts = script_counts(text)
    native = {k: v for k, v in counts.items() if k != "latin" and v > 0}
    if native:
        best = max(native, key=native.get)
        # A native script wins if it makes up a meaningful share of letters.
        if native[best] >= 0.3 * (counts["latin"] + sum(native.values())):
            return best
    words = [w.lower() for w in _WORD.findall(text)]
    if not words:
        return "unknown"
    hits = sum(1 for w in words if w in _HINGLISH_WORDS)
    if hits >= 2 or (hits >= 1 and len(words) <= 4):
        return "hinglish"
    return "english"


def language_matches(expected: str, reply: str) -> bool:
    """True if ``reply`` is in the expected language/script."""
    return detect_language(reply) == expected
