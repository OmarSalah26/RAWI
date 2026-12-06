"""Qwen3-ASR fine-tunes in the original ``qwen-asr`` layout, through the ``qwen-asr`` package
(extra ``rawi[qwencleo]``). Used by QwenCleo-ASR (Egyptian Arabic and Arabic-English
code-switching).

The ``qwen3_asr`` engine reads the transformers-native ``-hf`` checkpoints; fine-tunes saved by
the ``qwen-asr`` trainer keep the original layout (``thinker_config``) and ship no modeling code,
so they load through the package their authors used. ``qwen-asr`` pins ``transformers==4.57.6``,
which is why this is its own extra. The language is forced by name (``Arabic``); with
``language="auto"`` the model detects it. Its no-speech verdict becomes an empty transcript, and
English words stay in Latin script.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from rawi.engines.stt.qwen3 import NAME_TO_CODE
from rawi.engines.stt.torch_base import SAMPLE_RATE, TorchSTTEngine

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

CODE_TO_NAME = {code: name.capitalize() for name, code in NAME_TO_CODE.items()}
MAX_NEW_TOKENS = 512


class QwenAsrPackageEngine(TorchSTTEngine):
    EXTRA: ClassVar[str] = "qwencleo"
    MAX_PIECE_S: ClassVar[float] = 60.0
    AUTO_LANGUAGE: ClassVar[bool] = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._model: Any = None

    def _load_model(self, device: str) -> None:
        from qwen_asr import Qwen3ASRModel

        self._model = Qwen3ASRModel.from_pretrained(
            str(self.model_dir),
            dtype=self.torch_dtype(device),
            device_map=device,
            max_inference_batch_size=1,
            max_new_tokens=MAX_NEW_TOKENS,
        )

    def _unload_model(self) -> None:
        self._model = None

    def _transcribe_piece(
        self, audio: npt.NDArray[np.float32], language: str | None, opts: dict[str, Any]
    ) -> tuple[str, str | None]:
        name = CODE_TO_NAME.get(language) if language else None
        result = self._model.transcribe(audio=(audio, SAMPLE_RATE), language=name)[0]
        detected = str(result.language or "").split(",")[0].strip().lower()
        return str(result.text or ""), NAME_TO_CODE.get(detected)
