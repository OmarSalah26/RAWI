"""Cohere Transcribe 2 via transformers + torch (optional extra ``rawi[cohere2]``).

Cohere Transcribe 2 (2B, Apache-2.0, ungated) is the successor of Cohere Transcribe: 14
languages including Arabic, automatic language detection, and verbatim or clean transcripts.
It is native in transformers from 5.27 (``cohere_asr_v2``), so no remote code runs.

Options (manifest ``options``, ``rawi serve`` engine options, or per call):

* ``transcript_mode``: ``verbatim`` (default, keeps fillers and repetitions) or ``clean``.
* ``language="auto"`` lets the model detect the language (pass it on clips under 4 s).

Audio longer than 35 s is split at quiet points by Rawi and the pieces are joined. Device and
dtype follow the other torch engines (CUDA, then MPS, then CPU; FP32 on CPU, about 8.6 GB).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, ClassVar

from rawi.engines.stt.torch_base import SAMPLE_RATE, TorchSTTEngine
from rawi.errors import InvalidInputError, MissingExtraError

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

log = logging.getLogger("rawi.engines.cohere2")
EXTRA = "cohere2"
MIN_TRANSFORMERS = (5, 27)
MAX_NEW_TOKENS = 448
TRANSCRIPT_MODES = ("verbatim", "clean")


def transformers_supports_cohere2(minimum: tuple[int, int] = MIN_TRANSFORMERS) -> bool:
    """True when the installed transformers ships ``cohere_asr_v2``."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        parts = version("transformers").split(".")
        return (int(parts[0]), int(parts[1])) >= minimum
    except (PackageNotFoundError, ValueError, IndexError):
        return False


class Cohere2AsrEngine(TorchSTTEngine):
    EXTRA: ClassVar[str] = EXTRA
    MAX_PIECE_S: ClassVar[float] = 35.0
    AUTO_LANGUAGE: ClassVar[bool] = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._model: Any = None
        self._processor: Any = None

    def load(self) -> None:
        if not self.loaded and not transformers_supports_cohere2():
            log.error("%s needs transformers >= %d.%d", self.spec.name, *MIN_TRANSFORMERS)
            raise MissingExtraError(self.spec.name, EXTRA)
        super().load()

    def _load_model(self, device: str) -> None:
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        self._processor = AutoProcessor.from_pretrained(str(self.model_dir))
        self._model = AutoModelForSpeechSeq2Seq.from_pretrained(
            str(self.model_dir), dtype=self.torch_dtype(device)
        ).to(device)
        self._model.eval()

    def _unload_model(self) -> None:
        self._model = None
        self._processor = None

    def _smoke_test(self) -> None:
        import numpy as np

        self._generate(np.zeros(SAMPLE_RATE, dtype=np.float32), "ar", "verbatim", 4)

    def _mode(self, opts: dict[str, Any]) -> str:
        merged = {**self.spec.options, **self.opts, **opts}
        mode = str(merged.get("transcript_mode") or "verbatim").lower()
        if mode not in TRANSCRIPT_MODES:
            raise InvalidInputError(
                f"Unknown transcript_mode '{mode}' for {self.spec.name}.",
                fix="Use transcript_mode verbatim or transcript_mode clean",
            )
        return mode

    def _generate(
        self, audio: npt.NDArray[np.float32], language: str | None, mode: str, max_new_tokens: int
    ) -> str:
        import torch

        inputs = self._processor.apply_transcription_request(
            audio, language=language, transcript_mode=mode
        )
        chunk_index = inputs.pop("audio_chunk_index", None)
        inputs = inputs.to(self._model.device, dtype=self._model.dtype)
        with torch.inference_mode():
            out = self._model.generate(**inputs, max_new_tokens=max_new_tokens)
        text = self._processor.decode(out, skip_special_tokens=True, audio_chunk_index=chunk_index)
        if isinstance(text, list):
            text = text[0] if text else ""
        return str(text).strip()

    def _transcribe_piece(
        self, audio: npt.NDArray[np.float32], language: str | None, opts: dict[str, Any]
    ) -> tuple[str, str | None]:
        max_tokens = int(opts.get("max_new_tokens") or MAX_NEW_TOKENS)
        return self._generate(audio, language, self._mode(opts), max_tokens), None
