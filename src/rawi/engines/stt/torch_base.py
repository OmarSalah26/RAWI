"""Shared plumbing for the PyTorch STT engines added from the Open Universal Arabic ASR
Leaderboard (CTC models, Audar, Voxtral, Gemma 4, Seamless, SpeechBrain, ...).

Each engine lives behind an optional extra, so ``rawi --help`` stays torch-free. The base class
does what every engine needs the same way:

* the extra and the model files are checked before torch is imported, with errors that say
  the exact command to run;
* ``device="auto"`` tries CUDA, then Apple MPS, then CPU (same order as Cohere and Qwen3);
* audio is resampled to 16 kHz, silence is trimmed off the ends (models hallucinate on it),
  and long recordings are cut at the quietest point into pieces of at most ``MAX_PIECE_S``;
* the language is checked against the manifest before anything is loaded.

Subclasses implement ``_load_model(device)``, ``_unload_model()`` and
``_transcribe_piece(audio, language, opts)``.
"""

from __future__ import annotations

import itertools
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from rawi.audio.vad import is_silent, trim_silence
from rawi.engines.base import STTEngine, TranscriptResult
from rawi.engines.stt.cohere import candidate_devices
from rawi.errors import InvalidInputError, MissingExtraError, ModelNotPulledError
from rawi.registry.store import extra_installed

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

log = logging.getLogger("rawi.engines.stt")
SAMPLE_RATE = 16000


class TorchSTTEngine(STTEngine):
    """Base for torch STT engines. Options: ``threads`` (torch CPU threads, 0 = default)."""

    #: Optional dependency group (``pip install "rawi[<extra>]"``).
    EXTRA: ClassVar[str] = ""
    #: Longest piece of audio given to the model in one call.
    MAX_PIECE_S: ClassVar[float] = 30.0
    #: Whether the model can detect the language itself (``language="auto"``).
    AUTO_LANGUAGE: ClassVar[bool] = False
    #: Whether the engine can use Apple MPS (some ops are missing there).
    USE_MPS: ClassVar[bool] = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.active_device = "cpu"

    # ---- to implement --------------------------------------------------------------------

    def required_files(self) -> list[Path]:
        """Files that must exist in the model folder (checked before loading)."""
        return [self.model_dir / "config.json"]

    def _load_model(self, device: str) -> None:
        raise NotImplementedError

    def _unload_model(self) -> None:
        raise NotImplementedError

    def _transcribe_piece(
        self, audio: npt.NDArray[np.float32], language: str | None, opts: dict[str, Any]
    ) -> tuple[str, str | None]:
        """Transcribe one 16 kHz piece. Returns ``(text, detected language code or None)``."""
        raise NotImplementedError

    def torch_dtype(self, device: str) -> Any:
        """BF16 on GPUs; on CPU FP32 unless the manifest sets ``options.cpu_dtype`` (big models
        use ``bfloat16`` so they fit in RAM)."""
        import torch

        if device != "cpu":
            return torch.bfloat16
        return getattr(torch, str(self.spec.options.get("cpu_dtype", "float32")))

    def _smoke_test(self) -> None:
        """Run a tiny inference after loading on a GPU, so broken kernels fall back to CPU."""
        import numpy as np

        self._transcribe_piece(np.zeros(SAMPLE_RATE, dtype=np.float32), self._default_lang(), {})

    # ---- lifecycle -----------------------------------------------------------------------

    def _default_lang(self) -> str:
        langs = [code for code in self.spec.languages if code != "*"]
        return "ar" if "ar" in langs or not langs else langs[0]

    def load(self) -> None:
        if self.loaded:
            return
        if self.EXTRA and not extra_installed(self.EXTRA):
            raise MissingExtraError(self.spec.name, self.EXTRA)
        missing = [p for p in self.required_files() if not p.exists()]
        if missing:
            log.error("missing model files: %s", ", ".join(map(str, missing)))
            raise ModelNotPulledError(self.spec.name)
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        import torch

        threads = int(self.opts.get("threads") or 0)
        if threads:
            torch.set_num_threads(threads)
        mps = self.USE_MPS and torch.backends.mps.is_available()
        last_error: Exception | None = None
        for device in candidate_devices(self.device, torch.cuda.is_available(), mps):
            try:
                self._load_model(device)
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
                self._unload_model()
                last_error = exc
        else:
            raise RuntimeError(f"failed to load {self.spec.name}") from last_error
        self.loaded = True
        log.info("loaded %s on %s", self.spec.name, self.active_device)

    def unload(self) -> None:
        self._unload_model()
        self.loaded = False

    # ---- transcription -------------------------------------------------------------------

    def check_language(self, language: str | None) -> str | None:
        """Validate ``language``; returns the code to force, or ``None`` for auto-detection."""
        supported = [code for code in self.spec.languages if code != "*"]
        if language in (None, "", "auto"):
            return None if self.AUTO_LANGUAGE else self._default_lang()
        if supported and language not in supported and "*" not in self.spec.languages:
            raise InvalidInputError(
                f"{self.spec.name} does not support language '{language}'.",
                fix=f"Pass --language with one of: {', '.join(supported)}",
            )
        return language

    def transcribe(
        self,
        audio: npt.NDArray[np.float32],
        sample_rate: int,
        language: str | None = "ar",
        **opts: Any,
    ) -> TranscriptResult:
        from rawi.audio.io import resample
        from rawi.engines.stt.qwen3 import split_points

        lang = self.check_language(language)
        if not self.loaded:
            self.load()
        audio = resample(audio, sample_rate, SAMPLE_RATE)
        duration = len(audio) / SAMPLE_RATE
        audio = trim_silence(audio, SAMPLE_RATE)
        if is_silent(audio):  # nothing to transcribe; avoid hallucinated text
            return TranscriptResult("", lang or self._default_lang(), duration, None)
        max_s = self.MAX_PIECE_S
        bounds = [0, *split_points(audio, SAMPLE_RATE, max_s, max_s * 2 / 3), len(audio)]
        texts: list[str] = []
        detected: str | None = None
        for start, end in itertools.pairwise(bounds):
            piece = audio[start:end]
            if is_silent(piece):
                continue
            text, found = self._transcribe_piece(piece, lang, opts)
            detected = detected or found
            if text.strip():
                texts.append(text.strip())
        return TranscriptResult(" ".join(texts), lang or detected or self._default_lang(), duration)
