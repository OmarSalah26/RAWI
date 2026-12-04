"""SpeechT5 TTS (Microsoft architecture) fine-tuned for Arabic, via ``rawi[speecht5]``.

``MBZUAI/speecht5_tts_clartts_ar`` is SpeechT5 fine-tuned on the ClArTTS corpus (one male
Classical Arabic speaker, CC-BY-NC-4.0). It turns characters into a mel spectrogram; the
``microsoft/speecht5_hifigan`` vocoder (MIT, a manifest asset) turns that into 16 kHz audio.

The voice is an x-vector speaker embedding. The model card uses row 105 of the validation split
of ``herwoww/arabic_xvector_embeddings`` (MIT); that parquet file is a manifest asset and the
row is chosen with ``options.xvector_row`` (or per call with ``xvector_row``). The model was
trained on text without diacritics, so tashkeel is removed first. Pieces stay under 300
characters (the model's position limit is 600 text tokens). Speed is not supported.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rawi.engines.tts.torch_base import TorchTTSEngine, as_mono_float

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

log = logging.getLogger("rawi.engines.speecht5")

XVECTORS = "xvectors/validation-00000-of-00001.parquet"
VOCODER = "hifigan/pytorch_model.bin"
_TASHKEEL = re.compile("[ً-ْٰـ]")


def strip_tashkeel(text: str) -> str:
    return _TASHKEEL.sub("", text)


def read_xvector(path: Path, row: int) -> npt.NDArray[np.float32]:
    """Row ``row`` of the x-vector parquet file (first list column), as float32."""
    import numpy as np
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    column = next(
        (c for c in table.column_names if str(table.schema.field(c).type).startswith("list")),
        table.column_names[0],
    )
    values = table.column(column)[row].as_py()
    return np.asarray(values, dtype=np.float32)


class SpeechT5Engine(TorchTTSEngine):
    EXTRA = "speecht5"
    MAX_PIECE = 300

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._processor: Any = None
        self._model: Any = None
        self._vocoder: Any = None
        self._xvectors: dict[int, Any] = {}
        self.sample_rate = 16000

    def required_files(self) -> list[Path]:
        d = self.model_dir
        return [
            d / "config.json",
            d / "pytorch_model.bin",
            d / "spm_char.model",
            d / XVECTORS,
            d / VOCODER,
        ]

    def _load_model(self, device: str) -> None:
        from transformers import (
            SpeechT5ForTextToSpeech,
            SpeechT5HifiGan,
            SpeechT5HifiGanConfig,
            SpeechT5Processor,
        )

        d = self.model_dir
        vocoder_dir = d / "hifigan"
        if not (vocoder_dir / "config.json").is_file():
            # microsoft/speecht5_hifigan's config is exactly the library default.
            SpeechT5HifiGanConfig().save_pretrained(vocoder_dir)
        self._processor = SpeechT5Processor.from_pretrained(d)
        self._model = SpeechT5ForTextToSpeech.from_pretrained(d).to(device).eval()
        self._vocoder = SpeechT5HifiGan.from_pretrained(vocoder_dir).to(device).eval()

    def _unload_model(self) -> None:
        self._processor = None
        self._model = None
        self._vocoder = None
        self._xvectors = {}

    def speaker(self, row: int) -> Any:
        import torch

        if row not in self._xvectors:
            vec = read_xvector(self.model_dir / XVECTORS, row)
            self._xvectors[row] = torch.from_numpy(vec).unsqueeze(0)
        return self._xvectors[row].to(self._model.device)

    def prepare_text(self, text: str) -> str:
        return strip_tashkeel(text)

    def _generate(
        self, piece: str, voice: str, speed: float, opts: dict[str, Any]
    ) -> npt.NDArray[np.float32]:
        import torch

        row = int(self._option(opts, "xvector_row", 105))
        inputs = self._processor(text=piece, return_tensors="pt")
        with torch.inference_mode():
            wave = self._model.generate_speech(
                inputs["input_ids"].to(self._model.device),
                self.speaker(row),
                vocoder=self._vocoder,
            )
        return as_mono_float(wave)
