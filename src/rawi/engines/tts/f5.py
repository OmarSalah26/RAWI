"""F5-TTS family (SILMA TTS, Habibi) via ``rawi[f5]``.

F5-TTS is a flow-matching TTS that always speaks in the voice of a reference clip: it is given
the clip's mel spectrogram plus ``ref_text + text`` and fills in the rest. Each Rawi model ships
one reference clip (a manifest asset) and its transcript, so the voice is fixed per model.

Supported checkpoints (``options`` in the manifest):

* ``arch``: ``f5_v1_base`` (F5-TTS v1 Base, used by Habibi) or ``silma_v1_small`` (SILMA's
  150M variant).
* ``ckpt`` / ``vocab``: paths inside the model folder.
* ``use_ema``: read the EMA weights (Habibi) or the plain weights (SILMA).
* ``ref_audio`` / ``ref_text``: the voice clip (path inside the model folder) and transcript.
* ``dialect``: Habibi dialect tag (``MSA``, ``EGY``, ``IRQ``, ``MAR``, ``ALG``, ...). The text
  is wrapped as ``<tag>〈text〉`` like the Habibi reference code.
* ``tashkeel``: diacritize the text with CATT first (SILMA expects tashkeel).
* ``nfe_step``: flow-matching steps (quality vs speed).

The Vocos vocoder (``charactr/vocos-mel-24khz``, MIT) is a manifest asset; its tiny config is
written next to it on first load. Output is 24 kHz. Speed is supported.

Per call: ``nfe_step``, ``cfg_strength`` (default 2.0).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rawi.engines.tts.torch_base import TorchTTSEngine, as_bool, as_mono_float

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

log = logging.getLogger("rawi.engines.f5")

SAMPLE_RATE = 24000
HOP_LENGTH = 256
TARGET_RMS = 0.1
MAX_CLIP_S = 22.0  # reference + generated audio per call (Habibi's chunking rule)

ARCHS: dict[str, dict[str, Any]] = {
    "f5_v1_base": dict(
        dim=1024,
        depth=22,
        heads=16,
        ff_mult=2,
        text_dim=512,
        text_mask_padding=True,
        qk_norm=None,
        conv_layers=4,
        pe_attn_head=None,
        attn_backend="torch",
        attn_mask_enabled=False,
        checkpoint_activations=False,
    ),
    "silma_v1_small": dict(
        dim=768,
        depth=18,
        heads=12,
        ff_mult=2,
        text_dim=512,
        text_mask_padding=True,
        conv_layers=4,
        pe_attn_head=None,
        attn_backend="torch",
        attn_mask_enabled=False,
        checkpoint_activations=False,
    ),
}

#: Habibi dialect tags -> the marker characters the model was trained with.
DIALECT_IDS = {
    "UNK": "⓪",
    "MSA": "①",
    "SAU": "②",
    "UAE": "③",
    "ALG": "④",
    "IRQ": "⑤",
    "EGY": "⑥",
    "MAR": "⑦",
    "OMN": "⑧",
    "TUN": "⑨",
    "LEV": "⑩",
    "SDN": "⑪",
    "LBY": "⑫",
}

VOCOS_CONFIG = """\
feature_extractor:
  class_path: vocos.feature_extractors.MelSpectrogramFeatures
  init_args:
    sample_rate: 24000
    n_fft: 1024
    hop_length: 256
    n_mels: 100
    padding: center

backbone:
  class_path: vocos.models.VocosBackbone
  init_args:
    input_channels: 100
    dim: 512
    intermediate_dim: 1536
    num_layers: 8

head:
  class_path: vocos.heads.ISTFTHead
  init_args:
    dim: 512
    n_fft: 1024
    hop_length: 256
    padding: center
"""


def utf8_len(text: str) -> int:
    return len(text.encode("utf-8"))


def format_text(ref_text: str, text: str, dialect: str | None) -> str:
    """``ref_text + text``, wrapped in the Habibi dialect marker when a dialect is set."""
    if ref_text and utf8_len(ref_text[-1]) == 1:
        ref_text += " "
    joined = ref_text + text
    if dialect:
        return f"{DIALECT_IDS[dialect.upper()]}〈{joined}〉"
    return joined


def piece_budget(ref_text: str, ref_seconds: float, speed: float = 1.0) -> int:
    """Largest piece (UTF-8 bytes) that keeps reference + output under ``MAX_CLIP_S``."""
    rate = utf8_len(ref_text) / max(ref_seconds, 0.5)
    return max(60, int(rate * max(MAX_CLIP_S - ref_seconds, 4.0) * speed))


def frames_for(ref_frames: int, ref_text: str, text: str, speed: float) -> int:
    """Total mel frames (reference + generated), as F5's reference inference estimates it."""
    local_speed = 0.3 if utf8_len(text) < 10 else speed
    return ref_frames + int(ref_frames / max(utf8_len(ref_text), 1) * utf8_len(text) / local_speed)


class F5Engine(TorchTTSEngine):
    EXTRA = "f5"
    SUPPORTS_SPEED = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._model: Any = None
        self._vocoder: Any = None
        self._ref: Any = None  # torch tensor (1, T) at 24 kHz, RMS-normalized
        self._ref_audio: Any = None
        self._ref_rms = TARGET_RMS
        self._ref_seconds = 5.0
        self._budget = 200
        self.sample_rate = SAMPLE_RATE

    # ---- options -------------------------------------------------------------------------

    def _opt(self, key: str, default: Any = None) -> Any:
        return self.spec.options.get(key, default)

    @property
    def ref_text(self) -> str:
        return str(self._opt("ref_text", "")).strip()

    @property
    def dialect(self) -> str | None:
        value = self._opt("dialect")
        return str(value).upper() if value else None

    @property
    def max_piece(self) -> int:
        return self._budget

    def measure(self, piece: str) -> int | None:
        return utf8_len(piece) if piece.strip() else None

    def required_files(self) -> list[Path]:
        d = self.model_dir
        return [
            d / str(self._opt("ckpt", "model.pt")),
            d / str(self._opt("vocab", "vocab.txt")),
            d / str(self._opt("ref_audio", "ref/ref.wav")),
            d / "vocos" / "pytorch_model.bin",
        ]

    # ---- lifecycle -----------------------------------------------------------------------

    def _load_ref(self) -> None:
        import numpy as np

        from rawi.audio.io import decode

        path = self.model_dir / str(self._opt("ref_audio"))
        audio, _ = decode(path.read_bytes(), target_sr=SAMPLE_RATE)
        audio = audio.astype(np.float32)
        self._ref_seconds = len(audio) / SAMPLE_RATE
        rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size else TARGET_RMS
        self._ref_rms = rms
        if 0 < rms < TARGET_RMS:
            audio = audio * (TARGET_RMS / rms)
        self._ref_audio = audio
        self._budget = piece_budget(self.ref_text, self._ref_seconds)

    def _load_model(self, device: str) -> None:
        import torch
        from f5_tts.infer.utils_infer import load_model, load_vocoder
        from f5_tts.model import DiT

        arch_name = str(self._opt("arch", "f5_v1_base"))
        if arch_name not in ARCHS:
            raise ValueError(f"unknown F5 architecture '{arch_name}' (known: {', '.join(ARCHS)})")
        vocos_dir = self.model_dir / "vocos"
        config = vocos_dir / "config.yaml"
        if not config.is_file():
            config.write_text(VOCOS_CONFIG, encoding="utf-8")
        self._load_ref()
        if as_bool(self._opt("tashkeel", False)):
            self._configure_tashkeel()
        self._vocoder = load_vocoder("vocos", True, str(vocos_dir), device)
        self._model = load_model(
            DiT,
            dict(ARCHS[arch_name]),
            str(self.model_dir / str(self._opt("ckpt"))),
            mel_spec_type="vocos",
            vocab_file=str(self.model_dir / str(self._opt("vocab"))),
            ode_method="euler",
            use_ema=as_bool(self._opt("use_ema", True)),
            device=device,
        )
        self._ref = torch.from_numpy(self._ref_audio).unsqueeze(0).to(device)

    def _configure_tashkeel(self) -> None:
        from rawi.vendor.tiny_voca_ar import arabic_frontend

        d = self.model_dir / "catt" / "ed_model"
        arabic_frontend.configure_diacritizer(d / "encoder.onnx", d / "decoder.onnx")

    def _unload_model(self) -> None:
        self._model = None
        self._vocoder = None
        self._ref = None

    # ---- synthesis -----------------------------------------------------------------------

    def prepare_text(self, text: str) -> str:
        if as_bool(self._opt("tashkeel", False)) and self.loaded:
            from rawi.text import arabic
            from rawi.vendor.tiny_voca_ar import arabic_frontend

            if arabic.has_arabic(text):
                text = arabic_frontend.diacritize([text])[0] or text
        return text

    def _generate(
        self, piece: str, voice: str, speed: float, opts: dict[str, Any]
    ) -> npt.NDArray[np.float32]:
        import torch

        ref_frames = self._ref.shape[-1] // HOP_LENGTH
        duration = frames_for(ref_frames, self.ref_text, piece, speed)
        text = format_text(self.ref_text, piece, self.dialect)
        with torch.inference_mode():
            mel, _ = self._model.sample(
                cond=self._ref,
                text=[text],
                duration=duration,
                steps=int(self._option(opts, "nfe_step", 32)),
                cfg_strength=float(self._option(opts, "cfg_strength", 2.0)),
                sway_sampling_coef=-1.0,
            )
            mel = mel.to(torch.float32)[:, ref_frames:, :].permute(0, 2, 1)
            wave = self._vocoder.decode(mel)
        if self._ref_rms < TARGET_RMS:
            wave = wave * (self._ref_rms / TARGET_RMS)
        return as_mono_float(wave)
