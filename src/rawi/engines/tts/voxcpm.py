"""VoxCPM 2 (OpenBMB, Apache-2.0) via ``rawi[voxcpm]``.

A 2B tokenizer-free diffusion-autoregressive TTS with 48 kHz output. It reads Arabic text
directly (no language tag, no diacritizer). Without a reference clip the model invents a voice
from a short description put in parentheses before the text ("voice design"); Rawi's voices
are such descriptions, so the same voice name gives a similar voice every time. Pass your own
description as the voice, in parentheses, e.g. ``"(An old man, slow and deep voice)"``.

The optional denoiser and ``torch.compile`` are off (they need extra downloads and are fragile
on CPU and Apple Silicon). Speed is not supported.

Per call: ``cfg_value`` (default 2.0), ``steps`` (diffusion steps, default 10).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rawi.engines.base import SpeechResult
from rawi.engines.tts.torch_base import TorchTTSEngine, as_mono_float

if TYPE_CHECKING:
    from collections.abc import Iterator

    import numpy as np
    import numpy.typing as npt

log = logging.getLogger("rawi.engines.voxcpm")

#: Voice id -> voice-design description (English works best for the description itself).
VOICE_DESIGNS: dict[str, str] = {
    "male": "(An adult Arabic man, calm and clear voice, steady pace)",
    "female": "(An adult Arabic woman, warm and clear voice, steady pace)",
    "narrator": "(A deep male narrator voice, slow and expressive, like an audiobook)",
    "news": "(A professional female news anchor, crisp and confident)",
}


class VoxCPMEngine(TorchTTSEngine):
    EXTRA = "voxcpm"
    MAX_PIECE = 300

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._model: Any = None

    def required_files(self) -> list[Path]:
        d = self.model_dir
        return [d / "config.json", d / "model.safetensors", d / "audiovae.pth"]

    def _open(self, path: Path, device: str, **kwargs: Any) -> Any:
        from voxcpm import VoxCPM

        return VoxCPM(
            voxcpm_model_path=str(path),
            zipenhancer_model_path=None,
            enable_denoiser=False,
            optimize=False,
            device=device,
            **kwargs,
        )

    def _load_model(self, device: str) -> None:
        self._model = self._open(self.model_dir, device)
        self.sample_rate = int(self._model.tts_model.sample_rate)

    def _unload_model(self) -> None:
        self._model = None

    def synthesize_stream(
        self, text: str, voice: str | None = None, speed: float = 1.0, **opts: Any
    ) -> Iterator[SpeechResult]:
        # A voice in parentheses is a free-form design prompt, not a preset name.
        if voice and voice.strip().startswith("(") and voice.strip().endswith(")"):
            opts["_design"] = voice.strip()
            voice = None
        yield from super().synthesize_stream(text, voice=voice, speed=speed, **opts)

    def _generate(
        self, piece: str, voice: str, speed: float, opts: dict[str, Any]
    ) -> npt.NDArray[np.float32]:
        design = opts.get("_design") or VOICE_DESIGNS.get(voice, "")
        wav = self._model.generate(
            text=f"{design}{piece}",
            cfg_value=float(self._option(opts, "cfg_value", 2.0)),
            inference_timesteps=int(self._option(opts, "steps", 10)),
        )
        return as_mono_float(wav)
