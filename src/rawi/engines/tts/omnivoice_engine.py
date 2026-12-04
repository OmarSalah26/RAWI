"""OmniVoice (k2-fsa), a 600+ language zero-shot TTS, via ``rawi[omnivoice]``.

OmniVoice is a masked diffusion language model over Higgs Audio v2 tokens. Without a reference
clip it designs a voice from a short English description (``instruct``) built from fixed tags:
gender (``male``/``female``), age (``child`` … ``elderly``), pitch (``very low pitch`` …
``very high pitch``), ``whisper`` and some accents. Rawi's voices are such descriptions; any
other comma-separated tag list can be passed as ``voice`` too.

The model weights are CC-BY-NC-4.0 per the authors (code Apache-2.0); the ``audio_tokenizer``
subfolder is Boson AI's Higgs Audio v2 tokenizer under its own community license. Output is
24 kHz. Speed is supported.

Per call: ``num_step`` (default 32), ``guidance_scale`` (default 2.0).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rawi.engines.tts.torch_base import TorchTTSEngine, as_mono_float

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

log = logging.getLogger("rawi.engines.omnivoice")

VOICE_DESIGNS = {
    "male": "male, middle-aged, moderate pitch",
    "female": "female, young adult, moderate pitch",
    "deep": "male, elderly, low pitch",
    "young": "female, teenager, high pitch",
}


class OmniVoiceEngine(TorchTTSEngine):
    EXTRA = "omnivoice"
    MAX_PIECE = 300
    SUPPORTS_SPEED = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._model: Any = None

    def required_files(self) -> list[Path]:
        d = self.model_dir
        return [
            d / "config.json",
            d / "model.safetensors",
            d / "tokenizer.json",
            d / "audio_tokenizer" / "config.json",
            d / "audio_tokenizer" / "model.safetensors",
        ]

    def _load_model(self, device: str) -> None:
        import torch
        from omnivoice import OmniVoice

        dtype = torch.float16 if device == "cuda" else torch.float32
        model = OmniVoice.from_pretrained(str(self.model_dir), device_map=device, dtype=dtype)
        self._model = model
        self.sample_rate = int(getattr(model, "sampling_rate", None) or 24000)

    def _unload_model(self) -> None:
        self._model = None

    def resolve_voice(self, voice: str | None, warnings: list[str]) -> str:
        if voice and voice.lower() not in VOICE_DESIGNS and "," in voice:
            return voice.strip()  # a free-form tag list such as "female, elderly, low pitch"
        return super().resolve_voice(voice, warnings)

    def instruct(self, voice: str) -> str:
        return VOICE_DESIGNS.get(voice.lower(), voice) if voice else VOICE_DESIGNS["male"]

    def _generate(
        self, piece: str, voice: str, speed: float, opts: dict[str, Any]
    ) -> npt.NDArray[np.float32]:
        audios = self._model.generate(
            text=piece,
            language=str(self._option(opts, "language", "ar")),
            instruct=self.instruct(voice),
            speed=speed if speed != 1.0 else None,
            num_step=int(self._option(opts, "num_step", 32)),
            guidance_scale=float(self._option(opts, "guidance_scale", 2.0)),
        )
        return as_mono_float(audios[0])
