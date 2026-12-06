"""Supertonic 3 TTS on onnxruntime (CPU).

Four ONNX graphs: duration predictor, text encoder, flow-matching vector estimator (run
``steps`` times) and vocoder, at 44.1 kHz. Text goes in as Unicode characters wrapped in a
language tag, so there is no phonemizer or diacritizer. Voices are the ten preset style files
shipped with the model (``voice_styles/F1..F5, M1..M5``); custom voices are not supported.

Based on the MIT reference code in supertone-inc/supertonic (front end vendored in
``rawi/vendor/supertonic``).
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rawi.engines.base import SpeechResult, TTSEngine, stream_pieces
from rawi.errors import InvalidInputError, ModelNotPulledError
from rawi.text import arabic

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

log = logging.getLogger("rawi.engines.supertonic")

GRAPHS = ("duration_predictor", "text_encoder", "vector_estimator", "vocoder")
MAX_CHARS = 300  # the reference splits text into chunks of at most 300 characters
REFERENCE_SPEED = 1.05  # the reference default; Rawi's speed=1.0 maps to it
DEFAULT_STEPS = 8  # reference SDK default (higher = better quality, slower)
STEPS_RANGE = (1, 50)
SPEED_RANGE = (0.5, 2.0)
DEFAULT_SILENCE_S = 0.3


class SupertonicEngine(TTSEngine):
    """Options: ``threads`` (onnxruntime intra-op threads, 0 = auto).

    Per call: ``language`` (default ``ar``), ``steps`` (default 8), ``seed`` (int, for
    repeatable output), ``silence_ms`` between chunks (default 300).
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._sessions: dict[str, Any] = {}
        self._front: Any = None
        self._styles: dict[str, tuple[Any, Any]] = {}
        self.sample_rate = self.spec.sample_rate or 44100
        self.base_chunk_size = 512
        self.chunk_compress_factor = 6
        self.latent_dim = 24

    # ---- lifecycle -----------------------------------------------------------------------

    def _onnx_dir(self) -> Path:
        d = self.model_dir / "onnx"
        needed = [d / f"{g}.onnx" for g in GRAPHS] + [d / "tts.json", d / "unicode_indexer.json"]
        missing = [p for p in needed if not p.is_file()]
        if missing:
            log.error("missing model files: %s", ", ".join(map(str, missing)))
            raise ModelNotPulledError(self.spec.name)
        return d

    def load(self) -> None:
        if self.loaded:
            return
        import onnxruntime as ort

        from rawi.vendor.supertonic.text import UnicodeProcessor

        d = self._onnx_dir()
        cfg = json.loads((d / "tts.json").read_text(encoding="utf-8"))
        self.sample_rate = int(cfg["ae"]["sample_rate"])
        self.base_chunk_size = int(cfg["ae"]["base_chunk_size"])
        self.chunk_compress_factor = int(cfg["ttl"]["chunk_compress_factor"])
        self.latent_dim = int(cfg["ttl"]["latent_dim"])

        threads = int(self.opts.get("threads") or 0) or min(4, os.cpu_count() or 1)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self._sessions = {
            g: ort.InferenceSession(str(d / f"{g}.onnx"), so, providers=["CPUExecutionProvider"])
            for g in GRAPHS
        }
        self._front = UnicodeProcessor(str(d / "unicode_indexer.json"))
        self.loaded = True
        log.info("loaded %s (%d Hz, %d threads)", self.spec.name, self.sample_rate, threads)

    def unload(self) -> None:
        self._sessions = {}
        self._front = None
        self._styles = {}
        self.loaded = False

    # ---- voices --------------------------------------------------------------------------

    def resolve_voice(self, voice: str | None, warnings: list[str]) -> str:
        default = self.spec.default_voice or "M1"
        if voice is None:
            return default
        for v in self.spec.voices:
            if voice.lower() in (v.id.lower(), v.name.lower()):
                return v.id
        warnings.append(f"unknown voice '{voice}', using the default voice {default}")
        return default

    def _style(self, voice_id: str) -> tuple[Any, Any]:
        if voice_id not in self._styles:
            from rawi.vendor.supertonic.text import load_voice_style

            path = self.model_dir / "voice_styles" / f"{voice_id}.json"
            if not path.is_file():
                log.error("missing voice style file: %s", path)
                raise ModelNotPulledError(self.spec.name)
            self._styles[voice_id] = load_voice_style(str(path))
        return self._styles[voice_id]

    # ---- synthesis -----------------------------------------------------------------------

    def _infer(
        self,
        text: str,
        lang: str,
        style: tuple[Any, Any],
        steps: int,
        speed: float,
        rng: np.random.Generator,
    ) -> npt.NDArray[np.float32]:
        import numpy as np

        from rawi.vendor.supertonic.text import get_latent_mask

        style_ttl, style_dp = style
        text_ids, text_mask = self._front([text], [lang])
        s = self._sessions
        duration, *_ = s["duration_predictor"].run(
            None, {"text_ids": text_ids, "style_dp": style_dp, "text_mask": text_mask}
        )
        duration = np.asarray(duration, dtype=np.float32) / speed
        text_emb, *_ = s["text_encoder"].run(
            None, {"text_ids": text_ids, "style_ttl": style_ttl, "text_mask": text_mask}
        )
        wav_lengths = (duration * self.sample_rate).astype(np.int64)
        chunk = self.base_chunk_size * self.chunk_compress_factor
        latent_len = max(1, int((wav_lengths.max() + chunk - 1) // chunk))
        latent_mask = get_latent_mask(wav_lengths, self.base_chunk_size, self.chunk_compress_factor)
        latent_mask = latent_mask[:, :, :latent_len].astype(np.float32)
        noise = rng.standard_normal(
            (1, self.latent_dim * self.chunk_compress_factor, latent_len)
        ).astype(np.float32)
        xt = noise * latent_mask
        total = np.array([steps], dtype=np.float32)
        for step in range(steps):
            xt, *_ = s["vector_estimator"].run(
                None,
                {
                    "noisy_latent": xt,
                    "text_emb": text_emb,
                    "style_ttl": style_ttl,
                    "text_mask": text_mask,
                    "latent_mask": latent_mask,
                    "current_step": np.array([step], dtype=np.float32),
                    "total_step": total,
                },
            )
        wav, *_ = s["vocoder"].run(None, {"latent": xt})
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        return wav[: int(wav_lengths[0])] if wav_lengths[0] > 0 else wav

    def _chunks(self, text: str, lang: str, warnings: list[str]) -> list[str]:
        """Sentences that have something to read (split further later, see ``_pieces``)."""
        if lang == "ar":
            from rawi.vendor.tiny_voca_ar.numbers import expand_numbers

            text = expand_numbers(arabic.normalize(text))
        return [s for s in arabic.split_sentences(text) if any(c.isalnum() for c in s)]

    def _pieces(self, piece: str, warnings: list[str]) -> list[str]:
        """``piece`` split at clauses or words if over ``MAX_CHARS``."""

        def measure(part: str) -> int | None:
            return len(part) if any(c.isalnum() for c in part) else None

        def dropped(part: str) -> None:
            warnings.append(f"skipped a word too long to read: {part[:30]}")

        return arabic.chunk_by_budget(piece, measure, MAX_CHARS, dropped)

    def _prepare(
        self, text: str, voice: str | None, speed: float, opts: dict[str, Any], warnings: list[str]
    ) -> tuple[list[str], str, str, int]:
        lang = str(opts.get("language") or "ar")
        languages = self.spec.languages or ["ar"]
        if lang not in languages:
            raise InvalidInputError(
                f"{self.spec.name} does not support language '{lang}'.",
                fix=f"Use one of: {', '.join(languages)}",
            )
        if not SPEED_RANGE[0] <= speed <= SPEED_RANGE[1]:
            raise InvalidInputError(
                f"speed must be between {SPEED_RANGE[0]} and {SPEED_RANGE[1]}, got {speed}.",
                fix="Use a speed such as 0.8 (slower) or 1.2 (faster)",
            )
        steps = int(opts.get("steps", DEFAULT_STEPS))
        if not STEPS_RANGE[0] <= steps <= STEPS_RANGE[1]:
            raise InvalidInputError(
                f"steps must be between {STEPS_RANGE[0]} and {STEPS_RANGE[1]}, got {steps}.",
                fix=f"Leave steps unset (default {DEFAULT_STEPS}) or pass a value such as 5",
            )
        if not text or not text.strip():
            raise InvalidInputError(
                "The input text is empty.", fix=f'rawi run {self.spec.name} "مرحبا"'
            )
        if lang == "ar" and not arabic.has_arabic(text):
            raise InvalidInputError(
                "There is no Arabic text to read.",
                fix=f'rawi run {self.spec.name} "مرحبا بكم"',
            )
        if not self.loaded:
            self.load()
        chunks = self._chunks(text, lang, warnings)
        if not chunks:
            raise InvalidInputError(
                "There is nothing to read in the input text.",
                fix=f'rawi run {self.spec.name} "مرحبا بكم"',
            )
        return chunks, lang, self.resolve_voice(voice, warnings), steps

    def synthesize_stream(
        self, text: str, voice: str | None = None, speed: float = 1.0, **opts: Any
    ) -> Iterator[SpeechResult]:
        """One result per sentence, or per clause of a long sentence, as soon as it is ready.

        The pause between pieces is put at the start of the next piece, never at the end.
        ``split_clauses=False`` keeps whole sentences (the non-streaming path uses that).
        """
        import numpy as np

        warnings: list[str] = []
        sentences, lang, voice_id, steps = self._prepare(text, voice, speed, opts, warnings)
        style = self._style(voice_id)
        seed = opts.get("seed")
        rng = np.random.default_rng(None if seed is None else int(seed))
        silence_s = float(opts.get("silence_ms", DEFAULT_SILENCE_S * 1000)) / 1000
        gap = np.zeros(int(silence_s / 2 * self.sample_rate), dtype=np.float32)

        def render(piece: str) -> npt.NDArray[np.float32]:
            waves: list[npt.NDArray[np.float32]] = []
            for part in self._pieces(piece, warnings):
                waves += [self._infer(part, lang, style, steps, speed * REFERENCE_SPEED, rng), gap]
            return _limit(np.concatenate(waves[:-1])) if waves else np.zeros(0, np.float32)

        produced = yield from stream_pieces(
            sentences,
            render,
            self.sample_rate,
            warnings,
            sentence_pause_s=silence_s,
            split_clauses=str(opts.get("split_clauses", True)).lower() not in ("0", "false"),
        )
        if not produced:
            raise InvalidInputError(
                "There is nothing to read in the input text.",
                fix=f'rawi run {self.spec.name} "مرحبا بكم"',
            )

    def synthesize(
        self, text: str, voice: str | None = None, speed: float = 1.0, **opts: Any
    ) -> SpeechResult:
        import numpy as np

        opts["split_clauses"] = False  # whole sentences give the best prosody
        parts = list(self.synthesize_stream(text, voice=voice, speed=speed, **opts))
        audio = _limit(np.concatenate([p.audio for p in parts]))
        return SpeechResult(audio, self.sample_rate, [w for p in parts for w in p.warnings])


def _limit(audio: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Replace NaNs and scale down to a 0.99 peak if the vocoder overshoots."""
    import numpy as np

    audio = np.nan_to_num(audio, nan=0.0).astype(np.float32, copy=False)
    peak = float(np.abs(audio).max()) if audio.size else 0.0
    return audio * (0.99 / peak) if peak > 0.99 else audio
