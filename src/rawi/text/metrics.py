"""Character error rate with Arabic normalization, for tests and benchmarks."""

from __future__ import annotations

import re
import unicodedata

_TASHKEEL = re.compile(r"[ً-ْٰـ]")  # harakat, dagger alif, tatweel
_PUNCT = re.compile(r"[^\w\s]|_")


def normalize_arabic(text: str) -> str:
    """Strip tashkeel and punctuation; unify alef, ya and ta marbuta; collapse spaces."""
    text = unicodedata.normalize("NFC", text)
    text = _TASHKEEL.sub("", text)
    text = re.sub("[إأآٱ]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه")
    text = _PUNCT.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(reference: str, hypothesis: str) -> float:
    """Character error rate after ``normalize_arabic`` (spaces ignored)."""
    ref = normalize_arabic(reference).replace(" ", "")
    hyp = normalize_arabic(hypothesis).replace(" ", "")
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(ref, hyp) / len(ref)
