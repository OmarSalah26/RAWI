"""Kokoro / StyleTTS2 voices (Nabra-82M) via ``rawi[kokoro]``.

Nabra is an 82M Kokoro fine-tune for Modern Standard Arabic with one female voice (``af_msa``).
Its front end, reproduced here from the model card's ``arabic_g2p.py``:

1. drop bracketed citations and Latin-script words, tidy spaces;
2. diacritize with CATT (the model expects tashkeel; text that already has enough tashkeel is
   kept as written). The model card uses camel-tools; CATT is the alternative it names and the
   one Rawi already ships for tiny-voca;
3. phonemize with espeak-ng Arabic through misaki's ``EspeakG2P``;
4. remove espeak's mid-word syllable dots and emphasis/bracket marks, keeping ``ʕ`` and ``ħ``
   on the two extra vocabulary slots (7 and 8) the fine-tune added.

espeak-ng (GPL-3.0) comes from the ``espeakng-loader`` wheel and is called through
``phonemizer-fork`` (GPL-3.0); both are only installed with the optional extra.

Output is 24 kHz; at most 510 phonemes per model call. Speed is supported.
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

log = logging.getLogger("rawi.engines.kokoro")

EXTRA_SYMBOLS = {"ʕ": 7, "ħ": 8}  # ع and ح get their own embeddings in Nabra
PHONEME_FIXUPS = {"̪": "", "ˤ": "", "[": "", "]": "", "{": "", "}": ""}
_SYLLABLE_DOT = re.compile(r"(?<=\S)\.(?=\S)")
_LATIN_RUN = re.compile(r"[A-Za-z]+")
_CITATION = re.compile(r"\[[^\]]*\]")
_WS = re.compile(r"\s+")
_TASHKEEL = re.compile("[ً-ْٰ]")
_ARABIC_LETTER = re.compile("[ء-ي]")
MAX_PHONEMES = 510  # Kokoro context is 512 tokens including the two pad tokens


def normalize_text(text: str) -> str:
    text = _CITATION.sub(" ", text)
    text = _LATIN_RUN.sub(" ", text)
    return _WS.sub(" ", text).strip()


def is_diacritized(text: str, min_ratio: float = 0.2) -> bool:
    letters = len(_ARABIC_LETTER.findall(text))
    return letters > 0 and len(_TASHKEEL.findall(text)) / letters >= min_ratio


_PARAM_G = ".parametrizations.weight.original0"
_PARAM_V = ".parametrizations.weight.original1"


def legacy_weight_norm(state: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Rename ``torch.nn.utils.parametrizations.weight_norm`` keys to the legacy names.

    Nabra was saved by a Kokoro fork that uses the new parametrized weight norm
    (``...parametrizations.weight.original0/1``); the ``kokoro`` package on PyPI builds the
    model with the legacy ``weight_norm`` (``...weight_g/weight_v``) and loads with
    ``strict=False`` on a mismatch, which would silently leave the decoder untrained.
    Returns the renamed dict and whether anything changed.
    """
    changed = False
    out: dict[str, Any] = {}
    for key, value in state.items():
        if isinstance(value, dict):
            value, sub = legacy_weight_norm(value)
            changed |= sub
        elif key.endswith(_PARAM_G):
            key, changed = key[: -len(_PARAM_G)] + ".weight_g", True
        elif key.endswith(_PARAM_V):
            key, changed = key[: -len(_PARAM_V)] + ".weight_v", True
        out[key] = value
    return out, changed


def clean_phonemes(ph: str) -> str:
    ph = _SYLLABLE_DOT.sub("", ph)
    for old, new in PHONEME_FIXUPS.items():
        ph = ph.replace(old, new)
    return ph


class KokoroEngine(TorchTTSEngine):
    EXTRA = "kokoro"
    MAX_PIECE = MAX_PHONEMES
    SUPPORTS_SPEED = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._model: Any = None
        self._g2p: Any = None
        self._voices: dict[str, Any] = {}
        self._phonemes: dict[str, str] = {}

    def _weights(self) -> Path:
        return self.model_dir / str(self.spec.options.get("weights", "model.pth"))

    def required_files(self) -> list[Path]:
        d = self.model_dir
        files = [d / "config.json", self._weights()]
        files += [d / f"{v.id}.pt" for v in self.spec.voices]
        files += [
            d / "catt" / "ed_model" / "encoder.onnx",
            d / "catt" / "ed_model" / "decoder.onnx",
        ]
        return files

    def _load_model(self, device: str) -> None:
        import torch
        from kokoro import KModel
        from misaki.espeak import EspeakG2P

        from rawi.vendor.tiny_voca_ar import arabic_frontend

        d = self.model_dir
        catt = d / "catt" / "ed_model"
        arabic_frontend.configure_diacritizer(catt / "encoder.onnx", catt / "decoder.onnx")
        self._g2p = EspeakG2P(language=str(self.spec.options.get("espeak_language", "ar")))
        model = KModel(
            repo_id=self.spec.repo,
            config=str(d / "config.json"),
            model=str(self._legacy_weights()),
            disable_complex=True,
        )
        model.vocab.update(EXTRA_SYMBOLS)
        self._model = model.to(device).eval()
        self._voices = {
            v.id: torch.load(d / f"{v.id}.pt", map_location="cpu", weights_only=True)
            for v in self.spec.voices
        }

    def _legacy_weights(self) -> Path:
        """The weights with legacy weight-norm names (converted once, next to the original)."""
        import torch

        src = self._weights()
        converted = src.with_name(src.stem + ".rawi" + src.suffix)
        if converted.is_file() and converted.stat().st_mtime >= src.stat().st_mtime:
            return converted
        state, changed = legacy_weight_norm(torch.load(src, map_location="cpu", weights_only=True))
        if not changed:
            return src
        log.info("converting %s to legacy weight-norm names", src.name)
        torch.save(state, converted)
        return converted

    def _unload_model(self) -> None:
        self._model = None
        self._g2p = None
        self._voices = {}
        self._phonemes = {}

    # ---- text ----------------------------------------------------------------------------

    def prepare_text(self, text: str) -> str:
        text = normalize_text(text)
        if text and not is_diacritized(text) and self.loaded:
            from rawi.vendor.tiny_voca_ar import arabic_frontend

            text = arabic_frontend.diacritize([text])[0] or text
        return text

    def phonemize(self, piece: str) -> str:
        if piece not in self._phonemes:
            ph, _ = self._g2p(piece)
            self._phonemes[piece] = clean_phonemes(ph or "").strip()
        return self._phonemes[piece]

    def measure(self, piece: str) -> int | None:
        if not piece.strip():
            return None
        ph = self.phonemize(piece)
        return len(ph) if ph else None

    # ---- synthesis -----------------------------------------------------------------------

    def _generate(
        self, piece: str, voice: str, speed: float, opts: dict[str, Any]
    ) -> npt.NDArray[np.float32]:
        import torch

        ph = self.phonemize(piece)
        self._phonemes.pop(piece, None)
        pack = self._voices[voice or next(iter(self._voices))]
        ref_s = pack[min(len(ph), len(pack)) - 1]
        with torch.inference_mode():
            audio = self._model(ph, ref_s, speed)
        return as_mono_float(audio)
