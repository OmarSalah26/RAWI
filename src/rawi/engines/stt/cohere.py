"""Cohere Transcribe Arabic via transformers + torch (optional extra ``rawi[cohere]``).

Device: ``auto`` tries CUDA, then Apple MPS (with ``PYTORCH_ENABLE_MPS_FALLBACK=1``), then CPU.
If loading or a one-second smoke inference fails on a GPU device, it falls back to CPU.

``options.decoding: sygma`` (the ``sygma-ar`` entry) switches clips up to 35 s to Sygma's
decoding: 8-best beam search re-ranked with a word-count bonus and a filter for degenerate
hypotheses (``rawi.vendor.sygma``). Longer clips use the model's own chunked decoding.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Any

from rawi.audio.vad import is_silent, trim_silence
from rawi.engines.base import STTEngine, TranscriptResult
from rawi.errors import InvalidInputError, MissingExtraError, ModelNotPulledError
from rawi.registry.store import extra_installed

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

log = logging.getLogger("rawi.engines.cohere")
SAMPLE_RATE = 16000
MAX_NEW_TOKENS = 256


def candidate_devices(requested: str, cuda: bool, mps: bool) -> list[str]:
    """Devices to try in order. ``cpu`` is always the last resort."""
    if requested == "cpu":
        return ["cpu"]
    if requested == "mps":
        return ["mps", "cpu"] if mps else ["cpu"]
    if requested == "cuda":
        return ["cuda", "cpu"] if cuda else ["cpu"]
    out = []
    if cuda:
        out.append("cuda")
    if mps:
        out.append("mps")
    return [*out, "cpu"]


class CohereAsrEngine(STTEngine):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._model: Any = None
        self._processor: Any = None
        self.active_device = "cpu"

    def load(self) -> None:
        if self.loaded:
            return
        if not extra_installed("cohere"):
            raise MissingExtraError(self.spec.name, "cohere")
        if not (self.model_dir / "config.json").is_file():
            raise ModelNotPulledError(self.spec.name)
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        import torch
        from transformers import AutoProcessor, CohereAsrForConditionalGeneration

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
                self._model = CohereAsrForConditionalGeneration.from_pretrained(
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

    def _generate(self, audio: npt.NDArray[np.float32], language: str, max_new_tokens: int) -> str:
        import torch

        inputs = self._processor(
            audio, sampling_rate=SAMPLE_RATE, return_tensors="pt", language=language
        )
        chunk_index = inputs.pop("audio_chunk_index", None)
        inputs = inputs.to(self._model.device, dtype=self._model.dtype)
        with torch.inference_mode():
            out = self._model.generate(**inputs, max_new_tokens=max_new_tokens)
        if chunk_index is not None:
            text = self._processor.decode(
                out, skip_special_tokens=True, audio_chunk_index=chunk_index, language=language
            )
        else:
            text = self._processor.decode(out, skip_special_tokens=True)
        if isinstance(text, list):
            text = text[0] if text else ""
        return str(text).strip()

    def _generate_nbest(self, audio: npt.NDArray[np.float32], language: str) -> str:
        """Sygma decoding: 8-best beam search, re-ranked (see ``rawi.vendor.sygma``)."""
        import torch

        from rawi.vendor import sygma

        inputs = self._processor(
            audio, sampling_rate=SAMPLE_RATE, return_tensors="pt", language=language
        )
        inputs.pop("audio_chunk_index", None)
        inputs = inputs.to(self._model.device, dtype=self._model.dtype)
        max_new = int(len(audio) / SAMPLE_RATE * 12) + 20
        with torch.inference_mode():
            out = self._model.generate(
                **inputs,
                max_new_tokens=max_new,
                do_sample=False,
                num_beams=sygma.BEAMS,
                num_return_sequences=sygma.BEAMS,
                length_penalty=0.0,
                output_scores=True,
                return_dict_in_generate=True,
            )
        texts = self._processor.batch_decode(out.sequences, skip_special_tokens=True)
        scores = getattr(out, "sequences_scores", None)
        values = scores.float().tolist() if scores is not None else [0.0] * len(texts)
        hyps = [(str(t).strip(), float(v)) for t, v in zip(texts, values, strict=True)]
        beta = float(self.spec.options.get("beta", sygma.BETA))
        return str(sygma.select_hypothesis(hyps, beta=beta))

    def transcribe(
        self,
        audio: npt.NDArray[np.float32],
        sample_rate: int,
        language: str | None = "ar",
        **opts: Any,
    ) -> TranscriptResult:
        from rawi.audio.io import resample

        lang = language or "ar"  # no auto-detect in this model
        if lang not in self.spec.languages:
            raise InvalidInputError(
                f"{self.spec.name} supports {', '.join(self.spec.languages)}, not '{lang}'.",
                fix="Pass --language ar (or use whisper-turbo for other languages)",
            )
        if not self.loaded:
            self.load()
        audio = resample(audio, sample_rate, SAMPLE_RATE)
        duration = len(audio) / SAMPLE_RATE
        audio = trim_silence(audio, SAMPLE_RATE)
        if is_silent(audio):  # the model hallucinates on silence
            return TranscriptResult("", lang, duration, None)
        decoding = opts.get("decoding") or self.spec.options.get("decoding")
        if decoding == "sygma" and len(audio) / SAMPLE_RATE <= 35.0:
            return TranscriptResult(self._generate_nbest(audio, lang), lang, duration, None)
        max_tokens = int(opts.get("max_new_tokens", MAX_NEW_TOKENS))
        text = self._generate(audio, lang, max_tokens)
        return TranscriptResult(text, lang, duration, None)
