"""Whisper via faster-whisper (CTranslate2), CPU int8. Ungated: works without an HF token."""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Any

from rawi.audio.vad import is_silent, trim_silence
from rawi.engines.base import Segment, STTEngine, TranscriptResult
from rawi.errors import ModelNotPulledError

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

log = logging.getLogger("rawi.engines.faster_whisper")
SAMPLE_RATE = 16000


class FasterWhisperEngine(STTEngine):
    """Options: ``threads`` (CPU threads, 0 = auto), ``compute_type`` (default int8)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._model: Any = None

    def load(self) -> None:
        if self.loaded:
            return
        if not (self.model_dir / "model.bin").is_file():
            raise ModelNotPulledError(self.spec.name)
        from faster_whisper import WhisperModel

        threads = int(self.opts.get("threads") or 0) or min(8, os.cpu_count() or 1)
        # CTranslate2 has no Metal backend: Apple Silicon runs on the CPU (int8 is fast there).
        device = "cuda" if self.device == "cuda" else "cpu"
        self._model = WhisperModel(
            str(self.model_dir),
            device=device,
            compute_type=str(self.opts.get("compute_type", "int8")),
            cpu_threads=threads,
        )
        self.loaded = True
        log.info("loaded %s on %s (%d threads)", self.spec.name, device, threads)

    def unload(self) -> None:
        self._model = None
        self.loaded = False

    def transcribe(
        self,
        audio: npt.NDArray[np.float32],
        sample_rate: int,
        language: str | None = "ar",
        **opts: Any,
    ) -> TranscriptResult:
        from rawi.audio.io import resample

        if not self.loaded:
            self.load()
        audio = resample(audio, sample_rate, SAMPLE_RATE)
        duration = len(audio) / SAMPLE_RATE
        audio = trim_silence(audio, SAMPLE_RATE)
        if is_silent(audio):
            return TranscriptResult("", language or "ar", duration, [])
        segments_iter, info = self._model.transcribe(
            audio,
            language=language or None,
            beam_size=int(opts.get("beam_size", 5)),
            temperature=float(opts.get("temperature") or 0.0),
            initial_prompt=opts.get("prompt") or None,
            vad_filter=bool(opts.get("vad_filter", True)),
        )
        segments = [Segment(float(s.start), float(s.end), s.text.strip()) for s in segments_iter]
        text = " ".join(s.text for s in segments if s.text).strip()
        return TranscriptResult(text, info.language or language or "ar", duration, segments)
