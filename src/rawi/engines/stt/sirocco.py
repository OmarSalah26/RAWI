"""Sirocco-ASR-v1 (AI71) via transformers + torch (optional extra ``rawi[sirocco]``).

Sirocco is a fine-tune of Cohere Transcribe Arabic with an extra CTC head. Its decoder (beam
search rescored with the CTC head) is the repository's own ``modeling_hybrid.py``, so the model
loads with ``trust_remote_code=True``. Rawi pins the repository to one commit and loads it from
the local model folder, so only that reviewed copy of the code runs. transformers checks that
every package the file imports (julius, librosa) is installed, so the extra includes them.

Audio is resampled to 16 kHz here and passed as an array; recordings longer than 35 s are split
at quiet points by the model's own processor. Arabic only (dialects are detected implicitly).

Device: ``auto`` tries CUDA, then Apple MPS, then CPU, with the same fallback as Cohere. The
weights are bfloat16; on CPU they are loaded as float32 (about 8.5 GB of memory) unless the
``dtype`` option says ``bfloat16``.

License: CC-BY-NC-4.0 (non-commercial use only).
"""

from __future__ import annotations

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

log = logging.getLogger("rawi.engines.sirocco")
SAMPLE_RATE = 16000
EXTRA = "sirocco"
MIN_TRANSFORMERS = (5, 14)


def transformers_supports_sirocco(minimum: tuple[int, int] = MIN_TRANSFORMERS) -> bool:
    """True when the installed transformers is new enough for the model's remote code."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        parts = version("transformers").split(".")
        return (int(parts[0]), int(parts[1])) >= minimum
    except (PackageNotFoundError, ValueError, IndexError):
        return False


def _truthy(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


class SiroccoAsrEngine(STTEngine):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._model: Any = None
        self.active_device = "cpu"

    def load(self) -> None:
        if self.loaded:
            return
        if not extra_installed(EXTRA) or not transformers_supports_sirocco():
            raise MissingExtraError(self.spec.name, EXTRA)
        if not (self.model_dir / "config.json").is_file():
            raise ModelNotPulledError(self.spec.name)
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        import torch
        from transformers import AutoModelForSpeechSeq2Seq

        threads = int(self.opts.get("threads") or 0)
        if threads:
            torch.set_num_threads(threads)
        cpu_dtype = torch.bfloat16 if self.opts.get("dtype") == "bfloat16" else torch.float32
        devices = candidate_devices(
            self.device, torch.cuda.is_available(), torch.backends.mps.is_available()
        )
        last_error: Exception | None = None
        for device in devices:
            dtype = cpu_dtype if device == "cpu" else torch.bfloat16
            try:
                self._model = AutoModelForSpeechSeq2Seq.from_pretrained(
                    str(self.model_dir), dtype=dtype, trust_remote_code=True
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

        rng = np.random.default_rng(0)
        self._run((0.01 * rng.standard_normal(SAMPLE_RATE)).astype(np.float32), {})

    def unload(self) -> None:
        self._model = None
        self.loaded = False

    def _run(self, audio: npt.NDArray[np.float32], flags: dict[str, bool]) -> Any:
        """One call to the model's own ``transcribe()``, which returns the transcript."""
        return self._model.transcribe(audio, batch_size=1, **flags)

    def transcribe(
        self,
        audio: npt.NDArray[np.float32],
        sample_rate: int,
        language: str | None = "ar",
        **opts: Any,
    ) -> TranscriptResult:
        from rawi.audio.io import resample

        lang = "ar" if language in (None, "", "auto") else language
        if lang not in self.spec.languages:
            raise InvalidInputError(
                f"{self.spec.name} transcribes Arabic only, not '{lang}'.",
                fix="Pass --language ar (or use whisper-turbo for other languages)",
            )
        if not self.loaded:
            self.load()
        audio = resample(audio, sample_rate, SAMPLE_RATE)
        duration = len(audio) / SAMPLE_RATE
        audio = trim_silence(audio, SAMPLE_RATE)
        if is_silent(audio):  # long silence can come back as invented words
            return TranscriptResult("", lang, duration, None)
        merged = {**self.spec.options, **self.opts, **opts}
        flags: dict[str, bool] = {k: _truthy(merged[k]) for k in ("digits", "latin") if k in merged}
        text = self._run(audio, flags)
        return TranscriptResult(str(text or "").strip(), lang, duration, None)
