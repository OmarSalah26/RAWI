"""Masry-Speech (MLOps MENA, Apache-2.0) via ``rawi[voxcpm]``: Egyptian Arabic with English words.

A LoRA adapter on VoxCPM 2. The adapter folder holds only its own files; the base model is the
one Rawi already knows as ``spec.base_model`` (``voxcpm2``), in the folder next to it.

Text first goes through the model's own ``text_normalizer.py`` (pulled with the weights at a
pinned commit), which reads numbers, times, money and percentages in Egyptian and separates
``الـ`` from English words. It must see the raw text, before Rawi strips the tatweel and reads
numbers in Standard Arabic.

Voices: one with a ``ref_audio:<voice>`` option follows that clip, so every sentence sounds like
the same speaker. ``auto`` has none: the model picks a voice, which can change between sentences.
A description in parentheses works as in the VoxCPM engine.

Per call: ``cfg_value`` (default 1.5), ``steps`` (diffusion steps, default 10).
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rawi.engines.tts.torch_base import as_mono_float
from rawi.engines.tts.voxcpm import VoxCPMEngine

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

#: The author's soft onset: without it the first consonant can stutter.
ONSET = "، "


class MasrySpeechEngine(VoxCPMEngine):
    MAX_PIECE = 160  # the author's split_for_tts window

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._normalizer: Any = None

    @property
    def base_dir(self) -> Path:
        return self.model_dir.parent / (self.spec.base_model or "voxcpm2")

    def _reference(self, voice: str) -> Path | None:
        clip = self.spec.options.get(f"ref_audio:{voice}")
        return self.model_dir / str(clip) if clip else None

    def required_files(self) -> list[Path]:
        d, base = self.model_dir, self.base_dir
        clips = [self._reference(v.id) for v in self.spec.voices]
        return [
            d / "lora_weights.safetensors",
            d / "lora_config.json",
            d / "text_normalizer.py",
            *(c for c in clips if c is not None),
            base / "config.json",
            base / "model.safetensors",
            base / "audiovae.pth",
        ]

    def _load_normalizer(self) -> Any:
        spec = importlib.util.spec_from_file_location(
            "rawi_masry_speech_normalizer", self.model_dir / "text_normalizer.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.EgyptianTextNormalizer

    def _load_model(self, device: str) -> None:
        from voxcpm.model.voxcpm2 import LoRAConfig

        self._normalizer = self._load_normalizer()
        raw = json.loads((self.model_dir / "lora_config.json").read_text(encoding="utf-8"))
        config = LoRAConfig(**raw.get("lora_config", raw))
        self._model = self._open(self.base_dir, device, lora_config=config)
        # voxcpm only prints how many weights matched; a mismatch would play the plain base model.
        loaded, skipped = self._model.load_lora(str(self.model_dir))
        if skipped or not loaded:
            raise RuntimeError(
                f"the adapter does not fit {self.base_dir.name}: "
                f"{len(loaded)} weights loaded, {len(skipped)} skipped"
            )
        self.sample_rate = int(self._model.tts_model.sample_rate)

    def sentences(self, text: str) -> list[str]:
        # Line by line: the normalizer joins lines, and a newline ends a sentence.
        lines = (self._normalizer.normalize(line) for line in text.splitlines())
        return super().sentences("\n".join(line for line in lines if line))

    def _generate(
        self, piece: str, voice: str, speed: float, opts: dict[str, Any]
    ) -> npt.NDArray[np.float32]:
        design = opts.get("_design") or ""
        clip = None if design else self._reference(voice)
        wav = self._model.generate(
            text=f"{design}{ONSET}{piece}",
            reference_wav_path=str(clip) if clip else None,
            cfg_value=float(self._option(opts, "cfg_value", 1.5)),
            inference_timesteps=int(self._option(opts, "steps", 10)),
        )
        return as_mono_float(wav)
