"""CTC speech models through transformers (extra ``rawi[ctc]``): wav2vec2, w2v-BERT 2.0, MMS.

Greedy CTC decoding, no language model. MMS-1B-all is one multilingual model with a small
adapter per language: the manifest's ``options.target_lang`` (``ara``) picks the Arabic adapter,
and only that adapter is downloaded.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from rawi.engines.stt.torch_base import SAMPLE_RATE, TorchSTTEngine

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt


class HFCTCEngine(TorchSTTEngine):
    EXTRA: ClassVar[str] = "ctc"
    MAX_PIECE_S: ClassVar[float] = 30.0

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._model: Any = None
        self._processor: Any = None

    @property
    def target_lang(self) -> str | None:
        value = self.spec.options.get("target_lang")
        return str(value) if value else None

    def _load_model(self, device: str) -> None:
        from transformers import AutoModelForCTC, AutoProcessor

        kwargs: dict[str, Any] = {}
        if self.target_lang:  # MMS: load the language adapter and its vocabulary
            kwargs = {"target_lang": self.target_lang, "ignore_mismatched_sizes": True}
        self._processor = AutoProcessor.from_pretrained(str(self.model_dir), **kwargs)
        self._model = AutoModelForCTC.from_pretrained(str(self.model_dir), **kwargs).to(device)
        self._model.eval()

    def _unload_model(self) -> None:
        self._model = None
        self._processor = None

    def _transcribe_piece(
        self, audio: npt.NDArray[np.float32], language: str | None, opts: dict[str, Any]
    ) -> tuple[str, str | None]:
        import torch

        inputs = self._processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        inputs = inputs.to(self._model.device)
        with torch.inference_mode():
            logits = self._model(**inputs).logits
        ids = torch.argmax(logits, dim=-1)
        text = self._processor.batch_decode(ids)[0]
        return str(text), None
