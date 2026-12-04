"""Large TTS models that only run on Apple Silicon, through ``mlx-audio`` (``rawi[mlx]``).

Some Arabic TTS Arena models have no CPU or plain-PyTorch path (Voxtral TTS and Higgs Audio
TTS 3 need vLLM/SGLang on a GPU), but ``mlx-audio`` (MIT) runs them, and several others, on
a Mac with an M-series chip. The model folder is loaded with ``mlx_audio.tts.utils.load``,
which picks the architecture from its ``config.json``.

Voices (manifest ``options``):

* ``voice``: a preset name passed to the model (Voxtral: ``ar_male``). Rawi voice ids are
  passed as is, so any preset the model knows works.
* ``ref_audio`` / ``ref_text``: a reference clip (manifest asset) and its transcript, for the
  cloning models (Higgs, Fish S2, MOSS-TTS-Nano). Per voice: ``ref_audio:<voice>``.
* ``seed``: models that pick a random voice without a reference use a fixed seed by default,
  so every sentence keeps the same voice.

Some models fetch a small companion codec from the Hugging Face Hub on first use
(MOSS-TTS-Nano: its MOSS audio tokenizer). Licenses vary per model and most are
non-commercial; see ``rawi show <model>``.

Per call: ``temperature``, ``max_tokens``, ``seed``.
"""

from __future__ import annotations

import logging
import platform
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rawi.engines.tts.torch_base import TorchTTSEngine, as_mono_float
from rawi.errors import RawiError

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

log = logging.getLogger("rawi.engines.mlx_audio")


def apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine() == "arm64"


class MLXAudioEngine(TorchTTSEngine):
    EXTRA = "mlx"
    MAX_PIECE = 250

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._model: Any = None
        self._refs: dict[str, Any] = {}

    def voice_opt(self, key: str, voice: str, default: Any = None) -> Any:
        return self.spec.options.get(f"{key}:{voice}", self.spec.options.get(key, default))

    def required_files(self) -> list[Path]:
        d = self.model_dir
        files = [d / "config.json"]
        for v in self.spec.voices or []:
            ref = self.voice_opt("ref_audio", v.id)
            if ref:
                files.append(d / str(ref))
        return files

    def load(self) -> None:
        if not self.loaded and not apple_silicon():
            raise RawiError(
                f"{self.spec.name} runs only on a Mac with Apple Silicon (M1 or newer), "
                "through mlx-audio.",
                fix="rawi models available  (pick a model that runs on this machine)",
            )
        super().load()

    def _devices(self) -> list[str]:
        return ["mlx"]

    def _seed(self, seed: int) -> None:
        import mlx.core as mx

        mx.random.seed(seed)

    def _load_model(self, device: str) -> None:
        from mlx_audio.tts.utils import load

        self._model = load(str(self.model_dir))
        self.sample_rate = int(getattr(self._model, "sample_rate", None) or self.sample_rate)

    def _unload_model(self) -> None:
        self._model = None
        self._refs = {}

    def reference(self, voice: str) -> tuple[Any, str | None]:
        ref = self.voice_opt("ref_audio", voice)
        if not ref:
            return None, None
        text = self.voice_opt("ref_text", voice)
        if voice not in self._refs:
            path = str(self.model_dir / str(ref))
            if getattr(self._model, "preserve_ref_audio_path", False) is True:
                self._refs[voice] = path
            else:
                from mlx_audio.utils import load_audio

                self._refs[voice] = load_audio(path, sample_rate=self.sample_rate)
        return self._refs[voice], str(text) if text else None

    def generate_kwargs(self, voice: str, opts: dict[str, Any]) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"lang_code": str(self._option(opts, "language", "ar"))}
        preset = self.voice_opt("voice", voice)
        if preset:
            kwargs["voice"] = str(preset)
        for key in ("temperature", "max_tokens"):
            value = self._option(opts, key)
            if value is not None:
                kwargs[key] = value
        return kwargs

    def _generate(
        self, piece: str, voice: str, speed: float, opts: dict[str, Any]
    ) -> npt.NDArray[np.float32]:
        import numpy as np

        kwargs = self.generate_kwargs(voice, opts)
        ref_audio, ref_text = self.reference(voice)
        if ref_audio is not None:
            kwargs["ref_audio"] = ref_audio
            kwargs["ref_text"] = ref_text
        out = self._model.generate(text=piece, verbose=False, **kwargs)
        results = [out] if hasattr(out, "audio") else list(out)
        parts = [as_mono_float(np.asarray(r.audio)) for r in results]
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
