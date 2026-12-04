"""F5-TTS family (SILMA TTS, Habibi) via ``rawi[f5]``.

F5-TTS is a flow-matching TTS that always speaks in the voice of a reference clip: it is given
the clip's mel spectrogram plus ``ref_text + text`` and fills in the rest. Each Rawi model ships
one reference clip (a manifest asset) and its transcript, so the voice is fixed per model.

Supported checkpoints (``options`` in the manifest):

* ``arch``: ``f5_v1_base`` (F5-TTS v1 Base, used by Habibi), ``silma_v1_small`` (SILMA's
  150M variant) or ``f5_base_arabic`` (the 18-head, 8-conv-layer Base used by Arabic-F5-TTS).
* ``ckpt`` / ``vocab``: paths inside the model folder.
* ``use_ema``: read the EMA weights (Habibi) or the plain weights (SILMA).
* ``ref_audio`` / ``ref_text``: the voice clip (path inside the model folder) and transcript.
* ``dialect``: Habibi dialect tag (``MSA``, ``EGY``, ``IRQ``, ``MAR``, ``ALG``, ...). The text
  is wrapped as ``<tag>〈text〉`` like the Habibi reference code.
* ``tashkeel``: diacritize the text with CATT first (SILMA expects tashkeel).
* ``nfe_step`` / ``cfg_strength``: flow-matching steps and guidance (quality vs speed).

A model can offer several voices (for example the Habibi Unified model, one per dialect): the
keys ``ref_audio``, ``ref_text`` and ``dialect`` may be given per voice as ``ref_audio:<voice>``
and so on, falling back to the plain key.

The Vocos vocoder (``charactr/vocos-mel-24khz``, MIT) is a manifest asset; its tiny config is
written next to it on first load. Output is 24 kHz. Speed is supported.

Per call: ``nfe_step``, ``cfg_strength`` (default 2.0).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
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
    "f5_base_arabic": dict(
        dim=1024,
        depth=22,
        heads=18,
        ff_mult=2,
        text_dim=512,
        text_mask_padding=False,
        conv_layers=8,
        pe_attn_head=1,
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


@dataclass
class Reference:
    """One voice: the reference clip (24 kHz, RMS-normalized), its transcript and dialect tag."""

    audio: Any
    text: str
    dialect: str | None
    rms: float = TARGET_RMS
    seconds: float = 5.0
    tensor: Any = None


class F5Engine(TorchTTSEngine):
    EXTRA = "f5"
    SUPPORTS_SPEED = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._model: Any = None
        self._vocoder: Any = None
        self._refs: dict[str, Reference] = {}
        self._budget = 200
        self.sample_rate = SAMPLE_RATE

    # ---- options -------------------------------------------------------------------------

    def _opt(self, key: str, default: Any = None) -> Any:
        return self.spec.options.get(key, default)

    def voice_opt(self, key: str, voice: str, default: Any = None) -> Any:
        """Per-voice option (``key:voice``), else the plain key."""
        return self.spec.options.get(f"{key}:{voice}", self.spec.options.get(key, default))

    def voice_ids(self) -> list[str]:
        return [v.id for v in self.spec.voices] or ["default"]

    def ref_text(self, voice: str) -> str:
        return str(self.voice_opt("ref_text", voice, "")).strip()

    def dialect(self, voice: str) -> str | None:
        value = self.voice_opt("dialect", voice)
        return str(value).upper() if value else None

    @property
    def max_piece(self) -> int:
        return self._budget

    def measure(self, piece: str) -> int | None:
        return utf8_len(piece) if piece.strip() else None

    def required_files(self) -> list[Path]:
        d = self.model_dir
        refs = {str(self.voice_opt("ref_audio", v, "ref/ref.wav")) for v in self.voice_ids()}
        return [
            d / str(self._opt("ckpt", "model.pt")),
            d / str(self._opt("vocab", "vocab.txt")),
            *(d / r for r in sorted(refs)),
            d / "vocos" / "pytorch_model.bin",
        ]

    # ---- lifecycle -----------------------------------------------------------------------

    def _load_ref(self, voice: str) -> Reference:
        import numpy as np

        from rawi.audio.io import decode

        path = self.model_dir / str(self.voice_opt("ref_audio", voice))
        audio, _ = decode(path.read_bytes(), target_sr=SAMPLE_RATE)
        audio = audio.astype(np.float32)
        rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size else TARGET_RMS
        if 0 < rms < TARGET_RMS:
            audio = audio * (TARGET_RMS / rms)
        return Reference(
            audio=audio,
            text=self.ref_text(voice),
            dialect=self.dialect(voice),
            rms=rms,
            seconds=len(audio) / SAMPLE_RATE,
        )

    def _load_refs(self) -> None:
        self._refs = {v: self._load_ref(v) for v in self.voice_ids()}
        self._budget = min(piece_budget(r.text, r.seconds) for r in self._refs.values())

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
        self._load_refs()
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
        for ref in self._refs.values():
            ref.tensor = torch.from_numpy(ref.audio).unsqueeze(0).to(device)

    def _configure_tashkeel(self) -> None:
        from rawi.vendor.tiny_voca_ar import arabic_frontend

        d = self.model_dir / "catt" / "ed_model"
        arabic_frontend.configure_diacritizer(d / "encoder.onnx", d / "decoder.onnx")

    def _unload_model(self) -> None:
        self._model = None
        self._vocoder = None
        self._refs = {}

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

        ref = self._refs.get(voice) or next(iter(self._refs.values()))
        ref_frames = ref.tensor.shape[-1] // HOP_LENGTH
        duration = frames_for(ref_frames, ref.text, piece, speed)
        text = format_text(ref.text, piece, ref.dialect)
        with torch.inference_mode():
            mel, _ = self._model.sample(
                cond=ref.tensor,
                text=[text],
                duration=duration,
                steps=int(self._option(opts, "nfe_step", 32)),
                cfg_strength=float(self._option(opts, "cfg_strength", 2.0)),
                sway_sampling_coef=-1.0,
            )
            mel = mel.to(torch.float32)[:, ref_frames:, :].permute(0, 2, 1)
            wave = self._vocoder.decode(mel)
        if ref.rms < TARGET_RMS:
            wave = wave * (ref.rms / TARGET_RMS)
        return as_mono_float(wave)
