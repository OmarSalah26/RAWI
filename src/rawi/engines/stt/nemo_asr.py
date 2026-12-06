"""NVIDIA NeMo ASR models (extra ``rawi[nemo]``). Used by EgypTalk-ASR-v2 (Egyptian Arabic,
FastConformer Hybrid RNNT/CTC).

The model is one ``.nemo`` archive, restored from the pulled file (no network at load time).
Hybrid models decode with their RNNT head by default; ``options.decoder: ctc`` switches to the
CTC head (faster, a little less accurate). Audio is passed as 16 kHz arrays.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from rawi.engines.stt.torch_base import TorchSTTEngine

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

log = logging.getLogger("rawi.engines.nemo")


def hypothesis_text(item: Any) -> str:
    """NeMo returns strings, ``Hypothesis`` objects, or ``(best, all)`` tuples by version."""
    if isinstance(item, tuple | list):
        item = item[0] if item else ""
    if isinstance(item, tuple | list):  # best hypotheses list of a batch
        item = item[0] if item else ""
    return str(getattr(item, "text", item) or "")


class NemoAsrEngine(TorchSTTEngine):
    EXTRA: ClassVar[str] = "nemo"
    MAX_PIECE_S: ClassVar[float] = 30.0
    USE_MPS: ClassVar[bool] = False  # NeMo's RNNT decoding is not supported on MPS

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._model: Any = None

    @property
    def checkpoint(self) -> Path:
        found = sorted(self.model_dir.glob("*.nemo"))
        return found[0] if found else self.model_dir / "model.nemo"

    def required_files(self) -> list[Path]:
        return [self.checkpoint]

    def _load_model(self, device: str) -> None:
        import torch
        from nemo.collections.asr.models import ASRModel

        self._model = ASRModel.restore_from(str(self.checkpoint), map_location=torch.device(device))
        self._model.eval()
        decoder = self.spec.options.get("decoder")
        if decoder and hasattr(self._model, "change_decoding_strategy"):
            try:
                self._model.change_decoding_strategy(decoder_type=str(decoder))
            except TypeError:  # not a hybrid model
                log.warning("%s has no '%s' decoder; using its default", self.spec.name, decoder)

    def _unload_model(self) -> None:
        self._model = None

    def _transcribe_piece(
        self, audio: npt.NDArray[np.float32], language: str | None, opts: dict[str, Any]
    ) -> tuple[str, str | None]:
        out = self._model.transcribe([audio], batch_size=1, verbose=False)
        return hypothesis_text(out[0] if isinstance(out, list) else out), None
