# Vendored from https://huggingface.co/abedbanna/Sygma-ASR-Arabic
# (commit d9c4166bd3de6ed8e3ce0e166dcecbf6010771dd), file sygma_asr.py. Apache License 2.0.
# Sygma ASR Arabic by abedbanna. License: ./LICENSE
# Modified for Rawi: only the hypothesis selection is kept (no model loading, no torch);
# type hints added. See src/rawi/vendor/README.md.
"""Sygma's N-best selection for Cohere Transcribe Arabic.

8-best beam search (length_penalty 0) gives (text, summed log-prob) pairs; the pick maximizes
``log-prob + beta * word count`` (correcting beam search's bias toward short hypotheses) after
dropping degenerate hypotheses (runaway loops, symbol runs).
"""

from __future__ import annotations

import re
from collections import Counter

BETA = 1.0
BEAMS = 8
MAX_CLIP_S = 35.0
_ARABIC = re.compile(r"[ء-ي]")


def is_degenerate(text: str) -> bool:
    """True for decoding breakdowns: symbol-only output, long character runs, or word loops."""
    t = text.strip()
    if not t:
        return False
    if not _ARABIC.search(t) and re.fullmatch(r"[\W_]+", t):
        return True
    if re.search(r"([^\sء-ي])\1{4,}", t) or re.search(r"(.)\1{9,}", t):
        return True
    toks = re.findall(r"[ء-ي]+", t)
    if len(toks) >= 6:
        _, c = Counter(toks).most_common(1)[0]
        if c >= 6 and c / len(toks) >= 0.5:
            return True
    for n in (2, 3, 4):
        for i in range(len(toks) - 4 * n + 1):
            g = toks[i : i + n]
            if all(toks[i + k * n : i + (k + 1) * n] == g for k in range(1, 4)):
                return True
    return False


def normalize_arabic_text(text: str) -> str:
    """The Open Universal Arabic ASR Leaderboard's eval.py normalization."""
    text = re.sub(r'[!"#$%&\'()*+,\-./:;<=>?@\[\\\]^_`{|}~،؛؟]', "", text)
    text = re.sub(r"[ً-ْ]", "", text)
    text = re.sub("پ", "ب", text)
    text = re.sub("ڤ", "ف", text)
    text = re.sub(r"[آ]", "ا", text)
    text = re.sub(r"[أإ]", "ا", text)
    text = re.sub(r"[ؤ]", "و", text)
    text = re.sub(r"[ئ]", "ي", text)
    text = re.sub(r"[ء]", "", text)
    for e, w in zip("٠١٢٣٤٥٦٧٨٩", "0123456789", strict=True):
        text = text.replace(e, w)
    text = re.sub(r"(^|\s)و\s+", r"\1و", text)
    return re.sub(r"\s+", " ", text).strip()


def select_hypothesis(
    hyps: list[tuple[str, float]], beta: float = BETA, use_filter: bool = True
) -> str:
    """Pick one hypothesis from an N-best list (Sygma's "benchmark" mode)."""
    good = [h for h in hyps if not (use_filter and is_degenerate(h[0]))]
    best = max(good or hyps, key=lambda h: h[1] + beta * len(normalize_arabic_text(h[0]).split()))
    return best[0]
