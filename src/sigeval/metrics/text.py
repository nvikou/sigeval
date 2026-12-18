"""Text normalisation shared by lexical metrics (SQuAD-style, language-light)."""

from __future__ import annotations

import re
import string
import unicodedata

_ARTICLES = re.compile(r"\b(a|an|the|le|la|les|un|une|des|du)\b", re.UNICODE)
_PUNCT = str.maketrans("", "", string.punctuation + "«»“”’‘…")
_CITATION = re.compile(r"\[([A-Za-z0-9_.:\-]+)\]")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")

STOPWORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "and",
        "or",
        "of",
        "to",
        "in",
        "on",
        "for",
        "with",
        "by",
        "from",
        "at",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "which",
        "who",
        "whom",
        "what",
        "when",
        "where",
        "why",
        "how",
        "than",
        "then",
        "there",
        "their",
        "they",
        "them",
        "he",
        "she",
        "his",
        "her",
        "we",
        "our",
        "you",
        "your",
        "i",
        "me",
        "my",
        "not",
        "no",
        "do",
        "does",
        "did",
        "can",
        "could",
        "should",
        "would",
        "will",
        "shall",
        "may",
        "might",
        "must",
        "also",
        "into",
        "about",
        "over",
        "under",
        "between",
        "such",
        "so",
        "if",
        "but",
        "very",
        "more",
        "most",
        "le",
        "la",
        "les",
        "un",
        "une",
        "des",
        "du",
        "de",
        "et",
        "ou",
        "en",
        "dans",
        "par",
        "pour",
        "sur",
        "au",
        "aux",
        "est",
        "sont",
        "ce",
        "cette",
        "ces",
        "qui",
        "que",
        "quoi",
        "dont",
        "il",
        "elle",
        "ils",
        "elles",
        "nous",
        "vous",
        "je",
        "on",
        "ne",
        "pas",
        "plus",
    ]
)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = strip_citations(text)
    text = text.translate(_PUNCT)
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def tokens(text: str) -> list[str]:
    return normalize(text).split()


def content_tokens(text: str) -> list[str]:
    return [t for t in tokens(text) if t not in STOPWORDS]


def strip_citations(text: str) -> str:
    return _CITATION.sub("", text)


def extract_citations(text: str) -> list[str]:
    seen: dict[str, None] = {}
    for m in _CITATION.finditer(text):
        seen.setdefault(m.group(1), None)
    return list(seen)


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE.split(text.strip()) if s.strip()]


def lcs_length(a: list[str], b: list[str]) -> int:
    """Longest common subsequence, O(len(a)*len(b)) time, O(len(b)) memory."""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, start=1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]
