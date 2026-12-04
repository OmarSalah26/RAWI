"""Chatterbox Multilingual TTS (Resemble AI, MIT) and its fine-tunes, via ``rawi[chatterbox]``.

The model folder holds the files of a Chatterbox multilingual checkpoint: ``ve.pt`` (voice
encoder), a T3 text-to-token model (``t3_mtl23ls_v2.safetensors`` or ``..._v3``), ``s3gen.pt``
(token-to-wave), the grapheme tokenizer and ``conds.pt`` (the built-in voice). The model is
assembled here the same way as ``ChatterboxMultilingualTTS.from_local`` in the upstream package,
but with the T3 file taken from the manifest (``options.t3_file``), so V3 and community
fine-tunes such as Lahgtna load with the released ``chatterbox-tts`` from PyPI.

Output is 24 kHz. Chatterbox adds Resemble's imperceptible Perth watermark to every clip.
Speed is not supported (the model has no duration control).

Per call: ``exaggeration`` (0.25-2, default 0.5), ``cfg_weight`` (0-1, default 0.5),
``temperature`` (default 0.8), ``repetition_penalty`` (manifest default), ``language``
(default ``ar``).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rawi.engines.tts.torch_base import TorchTTSEngine, as_mono_float

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

log = logging.getLogger("rawi.engines.chatterbox")

DEFAULT_T3 = "t3_mtl23ls_v2.safetensors"
TOKENIZER = "grapheme_mtl_merged_expanded_v1.json"


class ChatterboxEngine(TorchTTSEngine):
    EXTRA = "chatterbox"
    MAX_PIECE = 250  # characters; the model generates at most 1000 speech tokens (~40 s) a call

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._model: Any = None

    def t3_file(self) -> str:
        return str(self.spec.options.get("t3_file", DEFAULT_T3))

    def required_files(self) -> list[Path]:
        d = self.model_dir
        return [d / "ve.pt", d / self.t3_file(), d / "s3gen.pt", d / TOKENIZER, d / "conds.pt"]

    def _load_model(self, device: str) -> None:
        import torch
        from chatterbox.models.s3gen import S3Gen
        from chatterbox.models.t3 import T3
        from chatterbox.models.t3.modules.t3_config import T3Config
        from chatterbox.models.tokenizers import MTLTokenizer
        from chatterbox.models.voice_encoder import VoiceEncoder
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS, Conditionals
        from safetensors.torch import load_file

        d = self.model_dir
        map_location = torch.device("cpu") if device in ("cpu", "mps") else None

        ve = VoiceEncoder()
        ve.load_state_dict(torch.load(d / "ve.pt", map_location=map_location, weights_only=True))
        ve.to(device).eval()

        t3 = T3(T3Config.multilingual())
        state = load_file(str(d / self.t3_file()))
        if "model" in state:
            state = state["model"][0]
        t3.load_state_dict(state)
        t3.to(device).eval()

        s3gen = S3Gen()
        s3gen.load_state_dict(
            torch.load(d / "s3gen.pt", map_location=map_location, weights_only=True)
        )
        s3gen.to(device).eval()

        tokenizer = MTLTokenizer(str(d / TOKENIZER))
        conds = Conditionals.load(d / "conds.pt", map_location=map_location).to(device)
        self._model = ChatterboxMultilingualTTS(t3, s3gen, ve, tokenizer, device, conds=conds)
        self.sample_rate = int(self._model.sr)

    def _unload_model(self) -> None:
        self._model = None

    def _generate(
        self, piece: str, voice: str, speed: float, opts: dict[str, Any]
    ) -> npt.NDArray[np.float32]:
        wav = self._model.generate(
            piece,
            language_id=str(self._option(opts, "language", "ar")),
            exaggeration=float(self._option(opts, "exaggeration", 0.5)),
            cfg_weight=float(self._option(opts, "cfg_weight", 0.5)),
            temperature=float(self._option(opts, "temperature", 0.8)),
            repetition_penalty=float(self._option(opts, "repetition_penalty", 2.0)),
        )
        return as_mono_float(wav)
