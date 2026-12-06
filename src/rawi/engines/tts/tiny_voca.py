"""tiny-voca-arabic TTS on onnxruntime (CPU).

Pipeline per sentence: numbers → words, CATT diacritization, MSA phonemes (vendored front end),
ONNX acoustic model + source-filter synth → 24 kHz float32. Sentences are joined with short
silences; anything over the model's phoneme budget is split first.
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

log = logging.getLogger("rawi.engines.tiny_voca")

SEMITONE = 0.058  # pitch_shift units per semitone (model card)
BUDGET_MARGIN = 12  # same safety margin as the reference demo
DEFAULT_SILENCE_MS = 120
SPEED_RANGE = (0.25, 4.0)


class TinyVocaEngine(TTSEngine):
    """Options: ``threads`` (onnxruntime intra-op threads, 0 = auto)."""

    # Vendored front-end module: phonemize(), drop(), NothingToPronounce, frontend_fingerprint().
    front_end = "rawi.vendor.tiny_voca_ar.text"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._session: Any = None
        self._front: Any = None
        self._numbers: Any = None
        self.sample_rate = self.spec.sample_rate or 24000
        self.budget = 500

    # ---- lifecycle -----------------------------------------------------------------------

    def _paths(self) -> tuple[Path, Path, Path, Path]:
        d = self.model_dir
        paths = (
            d / "onnx" / "model.onnx",
            d / "onnx" / "model.json",
            d / "catt" / "ed_model" / "encoder.onnx",
            d / "catt" / "ed_model" / "decoder.onnx",
        )
        missing = [p for p in paths if not p.is_file()]
        if missing:
            log.error("missing model files: %s", ", ".join(map(str, missing)))
            raise ModelNotPulledError(self.spec.name)
        return paths

    def load(self) -> None:
        if self.loaded:
            return
        import importlib

        import onnxruntime as ort

        from rawi.vendor.tiny_voca_ar import arabic_frontend, numbers

        text = importlib.import_module(self.front_end)

        model_path, meta_path, encoder, decoder = self._paths()
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.sample_rate = int(meta.get("sample_rate", self.sample_rate))
        self.budget = int(meta.get("max_tokens", 512)) - BUDGET_MARGIN
        expected = meta.get("frontend_fingerprint")
        if expected and expected != text.frontend_fingerprint():
            log.warning(
                "front-end fingerprint mismatch (model %s, vendored %s): speech may sound wrong",
                expected[:12],
                text.frontend_fingerprint()[:12],
            )

        threads = int(self.opts.get("threads") or 0) or min(4, os.cpu_count() or 1)
        os.environ.setdefault("CATT_THREADS", str(threads))
        arabic_frontend.configure_diacritizer(encoder, decoder)
        self._configure_front_end()
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self._session = ort.InferenceSession(
            str(model_path), so, providers=["CPUExecutionProvider"]
        )
        self._front = text
        self._numbers = numbers
        self.loaded = True
        log.info("loaded %s (budget %d phonemes, %d threads)", self.spec.name, self.budget, threads)

    def _configure_front_end(self) -> None:
        """Hook for subclasses whose front end needs model files (e.g. a phonemizer)."""

    def unload(self) -> None:
        self._session = None
        if self._front is not None:
            from rawi.vendor.tiny_voca_ar import arabic_frontend

            arabic_frontend._diacritizer = None  # release CATT sessions
        self._front = None
        self.loaded = False

    # ---- synthesis -----------------------------------------------------------------------

    def resolve_voice(self, voice: str | None, warnings: list[str]) -> int:
        if voice is None:
            return 0
        for v in self.spec.voices:
            if voice in (v.id, v.name):
                return int(v.id)
        warnings.append(f"unknown voice '{voice}', using the default voice")
        return 0

    def _phonemize(self, piece: str, case_endings: bool = True) -> Any | None:
        try:
            ph = self._front.phonemize(piece)
        except self._front.NothingToPronounce:
            return None
        if not case_endings and getattr(ph, "optional", None):
            # Dialect reading: drop the optional MSA case endings (i'rab, tanween) inside a phrase.
            ph = self._front.drop(ph, [i for i, o in enumerate(ph.optional) if o])
        return ph

    def _run(
        self, phones: Any, voice: int, speed: float, pitch_shift: float, pitch_range: float
    ) -> npt.NDArray[np.float32]:
        import numpy as np

        def one(v: float) -> npt.NDArray[np.float32]:
            return np.array([v], dtype=np.float32)

        audio, _durations = self._session.run(
            None,
            {
                "tokens": np.array([phones.ids], dtype=np.int64),
                "stress": np.array([phones.stress], dtype=np.int64),
                "voice": np.array([voice], dtype=np.int64),
                "speed": one(speed),
                "pitch_shift": one(pitch_shift * SEMITONE),
                "pitch_range": one(pitch_range),
            },
        )
        return np.asarray(audio[0], dtype=np.float32).reshape(-1)

    def _sentence_audio(
        self,
        sentence: str,
        voice: int,
        speed: float,
        pitch: float,
        prange: float,
        warnings: list[str],
        case_endings: bool = True,
    ) -> list[npt.NDArray[np.float32]]:
        cache: dict[str, Any] = {}

        def measure(piece: str) -> int | None:
            ph = cache.get(piece) or self._phonemize(piece, case_endings)
            if ph is None:
                return None
            cache[piece] = ph
            return len(ph)

        def dropped(piece: str) -> None:
            warnings.append(f"skipped a word too long to pronounce: {piece[:30]}")

        pieces = arabic.chunk_by_budget(sentence, measure, self.budget, dropped)
        return [self._run(cache[p], voice, speed, pitch, prange) for p in pieces]

    def _prepare(
        self, text: str, voice: str | None, speed: float, warnings: list[str]
    ) -> tuple[list[str], int]:
        if not self.loaded:
            self.load()
        if not SPEED_RANGE[0] <= speed <= SPEED_RANGE[1]:
            raise InvalidInputError(
                f"speed must be between {SPEED_RANGE[0]} and {SPEED_RANGE[1]}, got {speed}.",
                fix="Use a speed such as 0.8 (slower) or 1.2 (faster)",
            )
        if not text or not text.strip():
            raise InvalidInputError("The input text is empty.", fix='rawi run tiny-voca-ar "مرحبا"')
        skipped = arabic.skipped_spans(text)
        if skipped:
            warnings.append("non-Arabic text skipped: " + ", ".join(dict.fromkeys(skipped))[:200])
        if not arabic.has_arabic(text):
            raise InvalidInputError(
                "There is no Arabic text to read. This model reads Modern Standard Arabic only.",
                fix='rawi run tiny-voca-ar "مرحبا بكم"',
            )
        sentences = [
            arabic.ensure_final_punctuation(s)
            for s in arabic.split_sentences(self._numbers.expand_numbers(arabic.normalize(text)))
        ]
        return sentences, self.resolve_voice(voice, warnings)

    def synthesize_stream(
        self, text: str, voice: str | None = None, speed: float = 1.0, **opts: Any
    ) -> Iterator[SpeechResult]:
        """One result per sentence, or per clause of a long sentence, as soon as it is ready.

        The pause between pieces is put at the start of the next piece, never at the end.
        ``split_clauses=False`` keeps whole sentences (the non-streaming path uses that).
        """
        import numpy as np

        warnings: list[str] = []
        sentences, vid = self._prepare(text, voice, speed, warnings)
        pitch = float(opts.get("pitch_shift", 0.0))
        prange = float(opts.get("pitch_range", 1.0))
        case_endings = _as_bool(
            opts.get("case_endings", self.spec.options.get("case_endings", True))
        )
        pause_s = float(opts.get("silence_ms", DEFAULT_SILENCE_MS)) / 1000
        gap = np.zeros(int(pause_s / 2 * self.sample_rate), dtype=np.float32)

        def render(piece: str) -> npt.NDArray[np.float32]:
            waves = self._sentence_audio(piece, vid, speed, pitch, prange, warnings, case_endings)
            if not waves:
                return np.zeros(0, dtype=np.float32)
            joined: list[npt.NDArray[np.float32]] = []
            for w in waves:  # pieces cut for the phoneme budget get a clause pause
                joined += [w, gap]
            return _limit(np.concatenate(joined[:-1]))

        produced = yield from stream_pieces(
            sentences,
            render,
            self.sample_rate,
            warnings,
            sentence_pause_s=pause_s,
            split_clauses=_as_bool(opts.get("split_clauses", True)),
        )
        if not produced:
            raise InvalidInputError(
                "There is no Arabic text to read.", fix='rawi run tiny-voca-ar "مرحبا بكم"'
            )

    def synthesize(
        self, text: str, voice: str | None = None, speed: float = 1.0, **opts: Any
    ) -> SpeechResult:
        import numpy as np

        opts["split_clauses"] = False  # whole sentences give the best prosody
        chunks = list(self.synthesize_stream(text, voice=voice, speed=speed, **opts))
        audio = _limit(np.concatenate([c.audio for c in chunks]))
        warnings = [w for c in chunks for w in c.warnings]
        return SpeechResult(audio, self.sample_rate, warnings)


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() not in ("0", "false", "no", "off")
    return bool(value)


def _limit(audio: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Scale down to a 0.99 peak if the synth overshoots (as the reference demo does)."""
    import numpy as np

    audio = np.nan_to_num(audio, nan=0.0).astype(np.float32, copy=False)
    peak = float(np.abs(audio).max()) if audio.size else 0.0
    return audio * (0.99 / peak) if peak > 0.99 else audio
