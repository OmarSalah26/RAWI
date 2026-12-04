"""Coqui XTTS v2 and its Arabic fine-tunes (Fasih), via ``rawi[xtts]``.

XTTS is a GPT + HiFi-GAN TTS that speaks in a voice given as two conditioning tensors
(``gpt_cond_latent`` and ``speaker_embedding``). Voices come from one of two places:

* ``speakers_xtts.pth`` (XTTS v2): the 58 built-in studio speakers, addressed by name
  (``Ana Florence``, ``Damien Black``, ...); any of them can be passed as ``voice``.
* ``speaker_latents.pt`` (``options.latents``, Fasih): one precomputed voice.

Weights are under the Coqui Public Model License (non-commercial). The code that runs them,
``coqui-tts``, is MPL-2.0. Text is diacritized with CATT when ``options.tashkeel`` is set
(Fasih was trained on fully diacritized text). XTTS reads at most ~166 characters of Arabic per
call, so pieces stay under 160. Output is 24 kHz; speed is supported.

Per call: ``temperature`` (default 0.65), ``repetition_penalty`` (default 2.0), ``top_p``,
``top_k``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rawi.engines.tts.torch_base import TorchTTSEngine, as_bool, as_mono_float
from rawi.errors import InvalidInputError

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

log = logging.getLogger("rawi.engines.xtts")


class XTTSEngine(TorchTTSEngine):
    EXTRA = "xtts"
    MAX_PIECE = 160
    SUPPORTS_SPEED = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._model: Any = None
        self._latents: dict[str, tuple[Any, Any]] = {}
        self.sample_rate = 24000

    def _latents_file(self) -> str | None:
        value = self.spec.options.get("latents")
        return str(value) if value else None

    def required_files(self) -> list[Path]:
        d = self.model_dir
        files = [d / "config.json", d / "model.pth", d / "vocab.json"]
        latents = self._latents_file()
        files.append(d / latents if latents else d / "speakers_xtts.pth")
        if as_bool(self.spec.options.get("tashkeel", False)):
            files += [
                d / "catt" / "ed_model" / "encoder.onnx",
                d / "catt" / "ed_model" / "decoder.onnx",
            ]
        return files

    def _load_model(self, device: str) -> None:
        import torch
        from TTS.tts.configs.xtts_config import XttsConfig
        from TTS.tts.models.xtts import Xtts

        d = self.model_dir
        config = XttsConfig()
        config.load_json(str(d / "config.json"))
        model = Xtts.init_from_config(config)
        speakers = d / "speakers_xtts.pth"
        model.load_checkpoint(
            config,
            checkpoint_path=str(d / "model.pth"),
            vocab_path=str(d / "vocab.json"),
            use_deepspeed=False,
            speaker_file_path=str(speakers) if speakers.is_file() else None,
        )
        model.to(device)
        model.eval()  # Xtts.eval() returns None, so don't chain it
        self._model = model
        latents = self._latents_file()
        if latents:
            data = torch.load(d / latents, map_location=device, weights_only=True)
            self._latents = {
                self.spec.default_voice or "default": (
                    data["gpt_cond_latent"],
                    data["speaker_embedding"],
                )
            }
        if as_bool(self.spec.options.get("tashkeel", False)):
            from rawi.vendor.tiny_voca_ar import arabic_frontend

            catt = d / "catt" / "ed_model"
            arabic_frontend.configure_diacritizer(catt / "encoder.onnx", catt / "decoder.onnx")

    def _unload_model(self) -> None:
        self._model = None
        self._latents = {}

    def resolve_voice(self, voice: str | None, warnings: list[str]) -> str:
        # Any built-in XTTS speaker name is accepted, not only the ones listed in the manifest.
        if voice and not self._latents_file():
            for v in self.spec.voices:
                if voice.lower() in (v.id.lower(), v.name.lower()):
                    return v.id
            return voice
        return super().resolve_voice(voice, warnings)

    def conditioning(self, voice: str) -> tuple[Any, Any]:
        if voice in self._latents:
            return self._latents[voice]
        if self._latents:
            return next(iter(self._latents.values()))
        speakers = self._model.speaker_manager.speakers
        if voice not in speakers:
            names = ", ".join(sorted(speakers)[:8])
            raise InvalidInputError(
                f"'{voice}' is not an XTTS speaker (some of them: {names}, ...).",
                fix=f'rawi run {self.spec.name} "مرحبا" --voice "{self.spec.default_voice}"',
            )
        gpt_cond_latent, speaker_embedding = speakers[voice].values()  # same order as upstream
        return gpt_cond_latent, speaker_embedding

    def prepare_text(self, text: str) -> str:
        if as_bool(self.spec.options.get("tashkeel", False)) and self.loaded:
            from rawi.text import arabic
            from rawi.vendor.tiny_voca_ar import arabic_frontend

            if arabic.has_arabic(text):
                text = arabic_frontend.diacritize([text])[0] or text
        return text

    def _generate(
        self, piece: str, voice: str, speed: float, opts: dict[str, Any]
    ) -> npt.NDArray[np.float32]:
        import torch

        gpt_cond_latent, speaker_embedding = self.conditioning(voice)
        with torch.inference_mode():
            out = self._model.inference(
                piece,
                str(self._option(opts, "language", "ar")),
                gpt_cond_latent,
                speaker_embedding,
                temperature=float(self._option(opts, "temperature", 0.65)),
                repetition_penalty=float(self._option(opts, "repetition_penalty", 2.0)),
                top_p=float(self._option(opts, "top_p", 0.85)),
                top_k=int(self._option(opts, "top_k", 50)),
                speed=speed,
                enable_text_splitting=False,
            )
        return as_mono_float(out["wav"])
