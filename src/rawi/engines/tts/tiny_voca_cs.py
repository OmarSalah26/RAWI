"""tiny-voca-arabic-code-switching: MSA with English words mixed in, on onnxruntime (CPU).

Same ONNX contract as tiny-voca-ar (phoneme ids + stress in, 24 kHz audio out). The front end is
different: Arabic runs go through CATT + the MSA rules, English runs through dizione (CMUdict
lexicon + a small NumPy G2P), and ``الـ`` before an English word is read as the Arabic article.
The phonemizer data (``phonemizer/``) comes from the model repo via ``rawi pull``.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

from rawi.engines.tts.tiny_voca import SPEED_RANGE, TinyVocaEngine
from rawi.errors import InvalidInputError, ModelNotPulledError
from rawi.text import arabic

EXAMPLE = 'rawi run tiny-voca-ar-en "اجتماع الـ team غدا على Zoom"'
# Split after a sentence mark and a space (so "Node.js" and "3.5" stay whole), or at newlines.
_SENTENCE_END = re.compile(r"(?<=[.!?؟…])\s+|\s*\n\s*")
_SPEAKABLE = re.compile(r"[ء-يٱA-Za-z0-9٠-٩]")


class TinyVocaCodeSwitchEngine(TinyVocaEngine):
    """Arabic + English tiny-voca. Options: ``threads`` (onnxruntime threads, 0 = auto)."""

    front_end = "rawi.vendor.tiny_voca_cs.text"

    def _phonemizer_dir(self) -> Path:
        d = self.model_dir / "phonemizer"
        if not (d / "lexicon.tsv").is_file():
            raise ModelNotPulledError(self.spec.name)
        return d

    def _configure_front_end(self) -> None:
        from rawi.vendor import dizione
        from rawi.vendor.dizione.engine import Phonemizer

        # Load the English phonemizer from the pulled model files, not $DIZIONE_DATA.
        dizione._default = Phonemizer(self._phonemizer_dir())

    def unload(self) -> None:
        if self._front is not None:
            from rawi.vendor import dizione

            dizione.reset()
        super().unload()

    def _prepare(
        self, text: str, voice: str | None, speed: float, warnings: list[str]
    ) -> tuple[list[str], int]:
        if not self.loaded:
            self.load()
        if not SPEED_RANGE[0] <= speed <= SPEED_RANGE[1]:
            raise InvalidInputError(
                f"speed must be between {SPEED_RANGE[0]} and {SPEED_RANGE[1]}, got {speed}.",
                fix="Use a speed such as 0.8 (slower) or 1.2 (faster)",
            )
        if not text or not _SPEAKABLE.search(text):
            raise InvalidInputError("There is no Arabic or English text to read.", fix=EXAMPLE)
        # Keep Latin script, digits and the tatweel of "الـ meeting": the vendored front end
        # normalizes them itself (rawi.text.arabic.normalize would strip the tatweel).
        text = unicodedata.normalize("NFC", text)
        sentences = [
            arabic.ensure_final_punctuation(s.strip())
            for s in _SENTENCE_END.split(text)
            if s and s.strip()
        ]
        return sentences, self.resolve_voice(voice, warnings)
