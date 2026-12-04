"""Audar ASR V1 (Turbo and Flash) through transformers (extra ``rawi[audar]``).

Audar ships Qwen3-ASR checkpoints in the original ``qwen-asr`` layout (``thinker_config``), not
the transformers-native one the ``qwen3_asr`` engine reads, together with its own modeling code,
so it is loaded with ``trust_remote_code`` from the pulled (pinned) files. The prompt is the one
from the model card: an Arabic system instruction and the audio. The model prefixes its output
with ``language <Name><asr_text>``; that tag is stripped and gives the detected language, and
``language None`` (its no-speech verdict) becomes an empty transcript.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, ClassVar

from rawi.engines.stt.qwen3 import NAME_TO_CODE
from rawi.engines.stt.torch_base import SAMPLE_RATE, TorchSTTEngine

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

CODE_TO_NAME = {code: name.capitalize() for name, code in NAME_TO_CODE.items()}
ARABIC_PROMPT = "فرّغ الكلام العربي التالي."  # "Transcribe the following Arabic speech."
OTHER_PROMPT = "Transcribe the following speech."
MAX_NEW_TOKENS = 440  # the model card's setting for 30 s pieces
_TAG = re.compile(r"^\s*language\s+([A-Za-z]+)\s*(?:<asr_text>)?\s*")


def parse_output(raw: str) -> tuple[str, str | None]:
    """Strip the ``language <Name><asr_text>`` prefix. Returns ``(text, language name)``."""
    m = _TAG.match(raw)
    if not m:
        return raw.strip(), None
    name = m.group(1)
    if name.lower() == "none":  # no speech
        return "", None
    return raw[m.end() :].strip(), name


class AudarEngine(TorchSTTEngine):
    EXTRA: ClassVar[str] = "audar"
    MAX_PIECE_S: ClassVar[float] = 30.0

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._model: Any = None
        self._processor: Any = None

    def _load_model(self, device: str) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor

        dtype = torch.float32 if device == "cpu" else torch.bfloat16
        path = str(self.model_dir)
        self._processor = AutoProcessor.from_pretrained(path, trust_remote_code=True)
        self._model = AutoModelForCausalLM.from_pretrained(
            path, trust_remote_code=True, dtype=dtype
        ).to(device)
        self._model.eval()

    def _unload_model(self) -> None:
        self._model = None
        self._processor = None

    def _transcribe_piece(
        self, audio: npt.NDArray[np.float32], language: str | None, opts: dict[str, Any]
    ) -> tuple[str, str | None]:
        import torch

        system = ARABIC_PROMPT if language in (None, "ar") else OTHER_PROMPT
        conv = [
            {"role": "system", "content": system},
            {"role": "user", "content": [{"type": "audio"}]},
        ]
        text = self._processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
        inputs = self._processor(
            text=text, audio=audio, sampling_rate=SAMPLE_RATE, return_tensors="pt"
        ).to(self._model.device)
        inputs["input_features"] = inputs["input_features"].to(self._model.dtype)
        max_new = int(opts.get("max_new_tokens") or MAX_NEW_TOKENS)
        with torch.inference_mode():
            out = self._model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
        raw = self._processor.batch_decode(
            out[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )[0]
        transcript, name = parse_output(str(raw))
        return transcript, NAME_TO_CODE.get((name or "").lower())
