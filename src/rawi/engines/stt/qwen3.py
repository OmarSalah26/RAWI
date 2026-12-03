"""Qwen3-ASR via transformers + torch (optional extra ``rawi[qwen]``, transformers >= 5.13).

Uses the transformers-native checkpoints (``Qwen/Qwen3-ASR-*-hf``). The language is forced by
prefilling ``language <NAME><asr_text>``; with ``language=None`` or ``"auto"`` the model detects
it. Long recordings are cut into pieces of at most ``MAX_PIECE_S`` seconds at the quietest
point near each boundary, so memory and generation length stay bounded.

Device: ``auto`` tries CUDA, then Apple MPS, then CPU, with the same fallback as Cohere.
"""

from __future__ import annotations

import itertools
import logging
import os
from typing import TYPE_CHECKING, Any

from rawi.audio.vad import is_silent, trim_silence
from rawi.engines.base import STTEngine, TranscriptResult
from rawi.engines.stt.cohere import candidate_devices
from rawi.errors import InvalidInputError, MissingExtraError, ModelNotPulledError
from rawi.registry.store import extra_installed

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

log = logging.getLogger("rawi.engines.qwen3")
SAMPLE_RATE = 16000
EXTRA = "qwen"
MAX_PIECE_S = 60.0
MIN_PIECE_S = 40.0
TOKENS_PER_SECOND = 8  # generous upper bound for speech; generation stops at EOS anyway
MIN_NEW_TOKENS = 64

# Names the model prints after "language " (subset of transformers' LANGUAGE_CODE_TO_NAME).
NAME_TO_CODE = {
    "arabic": "ar",
    "english": "en",
    "french": "fr",
    "german": "de",
    "spanish": "es",
    "italian": "it",
    "portuguese": "pt",
    "russian": "ru",
    "turkish": "tr",
    "persian": "fa",
    "hindi": "hi",
    "chinese": "zh",
    "cantonese": "yue",
    "japanese": "ja",
    "korean": "ko",
    "indonesian": "id",
    "malay": "ms",
    "dutch": "nl",
}


def split_points(
    audio: npt.NDArray[np.float32],
    sample_rate: int,
    max_s: float = MAX_PIECE_S,
    min_s: float = MIN_PIECE_S,
    frame_ms: float = 100.0,
) -> list[int]:
    """Sample offsets where to cut ``audio`` so no piece is longer than ``max_s``.

    Each cut is placed at the quietest ``frame_ms`` frame between ``min_s`` and ``max_s``
    after the previous cut. Returns ``[]`` when the audio is already short enough.
    """
    import numpy as np

    max_n, min_n = int(max_s * sample_rate), int(min_s * sample_rate)
    frame = max(1, int(sample_rate * frame_ms / 1000))
    cuts: list[int] = []
    start = 0
    while len(audio) - start > max_n:
        lo, hi = start + min_n, start + max_n
        window = audio[lo:hi]
        n = len(window) // frame
        frames = window[: n * frame].reshape(n, frame).astype(np.float64)
        quietest = int(np.argmin(np.mean(frames**2, axis=1)))
        cut = lo + quietest * frame + frame // 2
        cuts.append(cut)
        start = cut
    return cuts


def transformers_supports_qwen3(minimum: tuple[int, int] = (5, 13)) -> bool:
    """True when the installed transformers has native Qwen3-ASR (rawi[cohere] allows older)."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        parts = version("transformers").split(".")
        return (int(parts[0]), int(parts[1])) >= minimum
    except (PackageNotFoundError, ValueError, IndexError):
        return False


class Qwen3AsrEngine(STTEngine):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._model: Any = None
        self._processor: Any = None
        self.active_device = "cpu"

    def load(self) -> None:
        if self.loaded:
            return
        if not extra_installed(EXTRA):
            raise MissingExtraError(self.spec.name, EXTRA)
        if not (self.model_dir / "config.json").is_file():
            raise ModelNotPulledError(self.spec.name)
        if not transformers_supports_qwen3():
            raise MissingExtraError(self.spec.name, EXTRA)
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        import torch
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        threads = int(self.opts.get("threads") or 0)
        if threads:
            torch.set_num_threads(threads)
        self._processor = AutoProcessor.from_pretrained(str(self.model_dir))
        devices = candidate_devices(
            self.device, torch.cuda.is_available(), torch.backends.mps.is_available()
        )
        last_error: Exception | None = None
        for device in devices:
            dtype = torch.float32 if device == "cpu" else torch.bfloat16
            try:
                self._model = AutoModelForMultimodalLM.from_pretrained(
                    str(self.model_dir), dtype=dtype
                ).to(device)
                self._model.eval()
                self.active_device = device
                if device != "cpu":
                    self._smoke_test()
                break
            except Exception as exc:  # fall back to the next device
                log.warning(
                    "could not run %s on %s (%s); trying the next device",
                    self.spec.name,
                    device,
                    exc,
                )
                self._model = None
                last_error = exc
        if self._model is None:
            raise RuntimeError(f"failed to load {self.spec.name}") from last_error
        self.loaded = True
        log.info("loaded %s on %s", self.spec.name, self.active_device)

    def _smoke_test(self) -> None:
        import numpy as np

        self._generate(np.zeros(SAMPLE_RATE, dtype=np.float32), "ar", max_new_tokens=4)

    def unload(self) -> None:
        self._model = None
        self._processor = None
        self.loaded = False

    def _generate(
        self, audio: npt.NDArray[np.float32], language: str | None, max_new_tokens: int
    ) -> tuple[str, str | None]:
        """Transcribe one piece. Returns ``(text, detected language name or None)``."""
        import torch

        inputs = self._processor.apply_transcription_request(audio=audio, language=language)
        inputs = inputs.to(self._model.device, self._model.dtype)
        with torch.inference_mode():
            out = self._model.generate(**inputs, max_new_tokens=max_new_tokens)
        new_tokens = out[:, inputs["input_ids"].shape[1] :]
        parsed = self._processor.decode(new_tokens, return_format="parsed")
        if isinstance(parsed, list):
            parsed = parsed[0] if parsed else {}
        return str(parsed.get("transcription") or "").strip(), parsed.get("language")

    def transcribe(
        self,
        audio: npt.NDArray[np.float32],
        sample_rate: int,
        language: str | None = "ar",
        **opts: Any,
    ) -> TranscriptResult:
        from rawi.audio.io import resample

        lang = None if language in (None, "", "auto") else language
        supported = [code for code in self.spec.languages if code != "*"]
        if lang is not None and lang not in supported:
            raise InvalidInputError(
                f"{self.spec.name} does not support language '{lang}'.",
                fix=f"Pass --language with one of: {', '.join(supported)} (or auto)",
            )
        if not self.loaded:
            self.load()
        audio = resample(audio, sample_rate, SAMPLE_RATE)
        duration = len(audio) / SAMPLE_RATE
        audio = trim_silence(audio, SAMPLE_RATE)
        if is_silent(audio):  # nothing to transcribe; avoid hallucinated text
            return TranscriptResult("", lang or "ar", duration, None)

        bounds = [0, *split_points(audio, SAMPLE_RATE), len(audio)]
        texts: list[str] = []
        detected: str | None = None
        for start, end in itertools.pairwise(bounds):
            piece = audio[start:end]
            if is_silent(piece):
                continue
            budget = int(opts.get("max_new_tokens") or 0) or max(
                MIN_NEW_TOKENS, int(len(piece) / SAMPLE_RATE * TOKENS_PER_SECOND)
            )
            text, name = self._generate(piece, lang, budget)
            detected = detected or name
            if text:
                texts.append(text)
        if lang is None:
            name = (detected or "").strip().lower()
            lang = NAME_TO_CODE.get(name, name or "ar")
        # No segments: the model gives no timestamps (that needs Qwen3-ForcedAligner).
        return TranscriptResult(" ".join(texts), lang, duration, None)
