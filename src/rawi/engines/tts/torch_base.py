"""Shared plumbing for the PyTorch TTS engines (Chatterbox, VoxCPM, F5, Kokoro).

Each of these lives behind an optional extra, so ``rawi --help`` and the base install stay
torch-free. The base class handles the parts every engine needs the same way:

* the extra and the model files are checked before torch is imported, with errors that say
  the exact command to run;
* ``device="auto"`` tries CUDA, then Apple MPS, then CPU (same order as the STT engines);
* text is normalized, numbers are read out in Arabic words, and the text is split into
  sentences, then into pieces no longer than the engine's budget;
* audio is produced one sentence at a time (streaming also cuts long sentences at commas and
  yields each clause as soon as it is ready), joined with a short silence and limited to a
  0.99 peak.

Subclasses implement ``_load_model(device)``, ``_unload_model()`` and ``_generate(piece, voice,
speed, opts)``.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from rawi.engines.base import SpeechResult, TTSEngine, stream_pieces
from rawi.engines.stt.cohere import candidate_devices
from rawi.errors import InvalidInputError, MissingExtraError, ModelNotPulledError
from rawi.registry.store import extra_installed
from rawi.text import arabic

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

log = logging.getLogger("rawi.engines.torch")

DEFAULT_SILENCE_MS = 150
SPEED_RANGE = (0.5, 2.0)


class TorchTTSEngine(TTSEngine):
    """Base for torch TTS engines. Options: ``threads`` (torch CPU threads, 0 = torch default).

    Per call: ``seed`` (int, repeatable output), ``silence_ms`` between sentences.
    """

    #: Optional dependency group (``pip install "rawi-speech[<extra>]"``).
    EXTRA: ClassVar[str] = ""
    #: Largest piece of text passed to the model in one call (as measured by ``measure``).
    MAX_PIECE: ClassVar[int] = 300
    #: Whether the model honours ``speed``; if not, other speeds give a warning.
    SUPPORTS_SPEED: ClassVar[bool] = False

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.sample_rate = self.spec.sample_rate or 24000
        self.active_device = "cpu"
        self._numbers: Any = None

    # ---- to implement --------------------------------------------------------------------

    def required_files(self) -> list[Path]:
        """Files that must exist in the model folder (checked before loading)."""
        return []

    def _load_model(self, device: str) -> None:
        raise NotImplementedError

    def _unload_model(self) -> None:
        raise NotImplementedError

    def _generate(
        self, piece: str, voice: str, speed: float, opts: dict[str, Any]
    ) -> npt.NDArray[np.float32]:
        raise NotImplementedError

    @property
    def max_piece(self) -> int:
        return self.MAX_PIECE

    def measure(self, piece: str) -> int | None:
        """Size of a piece in the engine's budget units (characters by default)."""
        return len(piece) if piece.strip() else None

    def prepare_text(self, text: str) -> str:
        """Hook for engine-specific text processing (after number expansion)."""
        return text

    # ---- lifecycle -----------------------------------------------------------------------

    def _check_files(self) -> None:
        missing = [p for p in self.required_files() if not p.is_file()]
        if missing:
            log.error("missing model files: %s", ", ".join(map(str, missing)))
            raise ModelNotPulledError(self.spec.name)

    def load(self) -> None:
        if self.loaded:
            return
        if self.EXTRA and not extra_installed(self.EXTRA):
            raise MissingExtraError(self.spec.name, self.EXTRA)
        self._check_files()
        from rawi.vendor.tiny_voca_ar import numbers

        self._numbers = numbers
        devices = self._devices()
        last_error: Exception | None = None
        for device in devices:
            try:
                self._load_model(device)
                self.active_device = device
                break
            except Exception as exc:  # fall back to the next device
                log.warning(
                    "could not load %s on %s (%s); trying the next device",
                    self.spec.name,
                    device,
                    exc,
                )
                self._unload_model()
                last_error = exc
        else:
            raise RuntimeError(f"failed to load {self.spec.name}") from last_error
        self.loaded = True
        log.info("loaded %s on %s", self.spec.name, self.active_device)

    def _devices(self) -> list[str]:
        """Devices to try in order. Imports the framework (torch here; the MLX engine overrides)."""
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        import torch

        threads = int(self.opts.get("threads") or 0)
        if threads:
            torch.set_num_threads(threads)
        return candidate_devices(
            self.device, torch.cuda.is_available(), torch.backends.mps.is_available()
        )

    def _seed(self, seed: int) -> None:
        import torch

        torch.manual_seed(seed)

    def unload(self) -> None:
        self._unload_model()
        self.loaded = False

    # ---- voices --------------------------------------------------------------------------

    def resolve_voice(self, voice: str | None, warnings: list[str]) -> str:
        default = self.spec.default_voice or ""
        if voice is None or voice == "":
            return default
        for v in self.spec.voices:
            if voice.lower() in (v.id.lower(), v.name.lower()):
                return v.id
        if self.spec.voices:
            names = ", ".join(v.id for v in self.spec.voices)
            warnings.append(f"unknown voice '{voice}' (known: {names}), using {default}")
        return default

    # ---- synthesis -----------------------------------------------------------------------

    def _option(self, opts: dict[str, Any], key: str, default: Any = None) -> Any:
        """Per-call option, else the model's default from the manifest, else ``default``."""
        if key in opts and opts[key] is not None:
            return opts[key]
        return self.spec.options.get(key, default)

    def sentences(self, text: str) -> list[str]:
        if not text or not text.strip():
            raise InvalidInputError(
                "The input text is empty.", fix=f'rawi run {self.spec.name} "مرحبا"'
            )
        if self._numbers is None:
            from rawi.vendor.tiny_voca_ar import numbers

            self._numbers = numbers
        expanded = self._numbers.expand_numbers(arabic.normalize(text))
        out = []
        for s in arabic.split_sentences(expanded):
            s = self.prepare_text(arabic.ensure_final_punctuation(s)).strip()
            if s:
                out.append(s)
        if not out:
            raise InvalidInputError(
                "There is nothing to read in the input text.",
                fix=f'rawi run {self.spec.name} "مرحبا بكم"',
            )
        return out

    def synthesize_stream(
        self, text: str, voice: str | None = None, speed: float = 1.0, **opts: Any
    ) -> Iterator[SpeechResult]:
        """One result per sentence, or per clause of a long sentence, as soon as it is ready.

        The pause between pieces is put at the start of the next piece, never at the end.
        ``split_clauses=False`` keeps whole sentences (the non-streaming path uses that).
        """
        import numpy as np

        if not SPEED_RANGE[0] <= speed <= SPEED_RANGE[1]:
            raise InvalidInputError(
                f"speed must be between {SPEED_RANGE[0]} and {SPEED_RANGE[1]}, got {speed}.",
                fix="Use a speed such as 0.8 (slower) or 1.2 (faster)",
            )
        warnings: list[str] = []
        if not text or not text.strip():
            raise InvalidInputError(
                "The input text is empty.", fix=f'rawi run {self.spec.name} "مرحبا"'
            )
        if not self.loaded:
            self.load()
        sentences = self.sentences(text)
        vid = self.resolve_voice(voice, warnings)
        if speed != 1.0 and not self.SUPPORTS_SPEED:
            warnings.append(f"{self.spec.name} does not support speed; using normal speed")
            speed = 1.0
        seed = self._option(opts, "seed")
        if seed is not None:
            self._seed(int(seed))
        pause_s = float(opts.get("silence_ms", DEFAULT_SILENCE_MS)) / 1000
        gap = np.zeros(int(pause_s / 2 * self.sample_rate), dtype=np.float32)

        def dropped(piece: str) -> None:
            warnings.append(f"skipped a word too long to read: {piece[:30]}")

        def render(piece: str) -> npt.NDArray[np.float32]:
            parts = arabic.chunk_by_budget(piece, self.measure, self.max_piece, dropped)
            waves = [w for w in (self._generate(p, vid, speed, opts) for p in parts) if w.size]
            if not waves:
                return np.zeros(0, dtype=np.float32)
            joined: list[npt.NDArray[np.float32]] = []
            for w in waves:  # pieces cut for the model's budget get a clause pause
                joined += [w, gap]
            return limit(np.concatenate(joined[:-1]))

        produced = yield from stream_pieces(
            sentences,
            render,
            lambda: self.sample_rate,
            warnings,
            sentence_pause_s=pause_s,
            split_clauses=as_bool(opts.get("split_clauses", True)),
        )
        if not produced:
            raise InvalidInputError(
                "The model produced no audio for this text.",
                fix=f'rawi run {self.spec.name} "مرحبا بكم"',
            )

    def synthesize(
        self, text: str, voice: str | None = None, speed: float = 1.0, **opts: Any
    ) -> SpeechResult:
        import numpy as np

        opts["split_clauses"] = False  # whole sentences give the best prosody
        chunks = list(self.synthesize_stream(text, voice=voice, speed=speed, **opts))
        audio = limit(np.concatenate([c.audio for c in chunks]))
        warnings = [w for c in chunks for w in c.warnings]
        return SpeechResult(audio, self.sample_rate, warnings)


def as_mono_float(audio: Any) -> npt.NDArray[np.float32]:
    """Torch tensor or array of any shape (1, T), (T,), (C, T) to a mono float32 vector."""
    import numpy as np

    if hasattr(audio, "detach"):
        audio = audio.detach().float().cpu().numpy()
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.reshape(-1, arr.shape[-1]).mean(axis=0) if arr.shape[0] <= 2 else arr.reshape(-1)
    return arr.reshape(-1)


def limit(audio: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Replace NaNs and scale down to a 0.99 peak if the model overshoots."""
    import numpy as np

    audio = np.nan_to_num(audio, nan=0.0).astype(np.float32, copy=False)
    peak = float(np.abs(audio).max()) if audio.size else 0.0
    return audio * (0.99 / peak) if peak > 0.99 else audio


def as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() not in ("0", "false", "no", "off")
    return bool(value)
