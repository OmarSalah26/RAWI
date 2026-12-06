"""Arabic text handling for TTS: normalization, sentence splitting, phoneme-budget chunking.

Pure Python, no model dependencies. The chunking mirrors the tiny-voca-arabic demo: split into
sentences, and only when a sentence is over the model's phoneme budget split it at clause
punctuation, then into halves between words.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable

TATWEEL = "ـ"
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_SENTENCE_END = re.compile(r"(?<=[.!?؟…\n])\s*(?=\S)")
_CLAUSE_END = re.compile(r"(?<=[،,;؛:])\s+")
_ARABIC_LETTER = re.compile(r"[ء-يٱ-ۓۺ-ۿ]")
# Latin letters and pictographs are skipped by the front end; we report them as warnings.
_SKIPPED = re.compile(
    r"[A-Za-zÀ-ɏ]+|[\U0001F000-\U0001FAFF☀-➿]+",
)
SENTENCE_FINAL = ".!?؟…"


def normalize(text: str) -> str:
    """NFC, Arabic-Indic and Persian digits to ASCII, no tatweel, collapsed spaces.

    Newlines are kept (they end sentences); other whitespace runs become one space.
    """
    text = unicodedata.normalize("NFC", text).replace(TATWEEL, "").translate(_DIGITS)
    lines = (re.sub(r"[^\S\n]+", " ", line).strip() for line in text.split("\n"))
    return "\n".join(line for line in lines if line)


def split_sentences(text: str) -> list[str]:
    """Split at ``. ! ? ؟ …`` and newlines, keeping the punctuation with its sentence."""
    out = []
    for part in _SENTENCE_END.split(normalize(text)):
        part = part.replace("\n", " ").strip()
        if part:
            out.append(part)
    return out


def ensure_final_punctuation(sentence: str) -> str:
    """The model's prosody expects a sentence-final mark; add a full stop if missing."""
    return sentence if sentence[-1:] in SENTENCE_FINAL else sentence + "."


def split_oversized(piece: str) -> list[str]:
    """Split a too-long piece: at clause punctuation first, else into two halves between words.

    Returns ``[]`` when the piece is a single word and cannot be split further.
    """
    parts = [p for p in _CLAUSE_END.split(piece) if p.strip()]
    if len(parts) > 1:
        return parts
    words = piece.split()
    if len(words) < 2:
        return []
    half = len(words) // 2
    return [" ".join(words[:half]), " ".join(words[half:])]


def chunk_by_budget(
    sentence: str,
    measure: Callable[[str], int | None],
    budget: int,
    on_drop: Callable[[str], None] | None = None,
) -> list[str]:
    """Pieces of ``sentence`` whose ``measure`` (phoneme count) fits ``budget``.

    ``measure`` returns ``None`` when a piece has nothing to pronounce; such pieces are skipped.
    A single word over budget is dropped and reported through ``on_drop``.
    """
    n = measure(sentence)
    if n is None:
        return []
    if n <= budget:
        return [sentence]
    parts = split_oversized(sentence)
    if not parts:
        if on_drop:
            on_drop(sentence)
        return []
    out: list[str] = []
    for part in parts:
        out.extend(chunk_by_budget(part, measure, budget, on_drop))
    return out


def has_arabic(text: str) -> bool:
    return bool(_ARABIC_LETTER.search(text))


def skipped_spans(text: str) -> list[str]:
    """Latin words and emoji the Arabic front end will not pronounce."""
    return [m.group(0) for m in _SKIPPED.finditer(text)]


#: Sentences longer than this are cut at clause punctuation when streaming, so the first audio
#: is ready after one short clause instead of a whole long sentence.
CLAUSE_SPLIT_CHARS = 50


def split_clauses(sentence: str, max_chars: int = CLAUSE_SPLIT_CHARS) -> list[str]:
    """Cut a long sentence at ``، , ; ؛ :`` (punctuation stays with its clause).

    Sentences of at most ``max_chars`` characters, or with no clause punctuation, come back
    whole.
    """
    sentence = sentence.strip()
    if len(sentence) <= max_chars:
        return [sentence] if sentence else []
    parts = [p.strip() for p in _CLAUSE_END.split(sentence) if p.strip()]
    return parts or [sentence]
