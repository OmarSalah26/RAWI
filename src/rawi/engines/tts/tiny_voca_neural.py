"""tiny-voca-neural Egyptian code-switching TTS on onnxruntime (CPU).

Egyptian Arabic with English words mixed in ("الـ meeting بتاع الـ team على Zoom"), two voices,
24 kHz. tiny-voca's acoustic model with a small neural generator in place of the source-filter
synthesizer, exported to ONNX by the author (inputs: tokens, stress, voice, speed).

The front end is the model's own, pulled with the weights at a pinned commit and imported from
the model folder (``code/``): ``tiny_voca/text.py`` (runs of Arabic and English, the ``الـ``
article before English words), ``arz_frontend`` (Egyptian normalization, lexicon, gender
agreement) and ``dizione`` (English, CMUdict + a NumPy G2P, data in ``phonemizer/``). It is pure
Python + NumPy; ``tiny_voca/text.py`` is loaded on its own so the package's torch code never
runs. ``arz_frontend`` calls the Cairene espeak-ng fork, which ``rawi pull`` compiles once
(:mod:`rawi.engines.tts.espeak_arz`).

Pitch shifting is not supported by the neural generator (it is ignored, with a warning).
"""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
import unicodedata
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rawi.engines.base import SpeechResult
from rawi.engines.tts import espeak_arz
from rawi.engines.tts.tiny_voca import BUDGET_MARGIN, SPEED_RANGE, TinyVocaEngine
from rawi.engines.tts.tiny_voca_cs import _SENTENCE_END, _SPEAKABLE
from rawi.errors import InvalidInputError, ModelNotPulledError
from rawi.text import arabic

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

    from rawi.registry.manifest import ModelSpec

log = logging.getLogger("rawi.engines.tiny_voca_neural")

ONNX_FILE = "tiny-voca-neural-egyptian-fp32.onnx"
TEXT_MODULE = "rawi_tiny_voca_neural_text"
EXAMPLE = 'rawi run tiny-voca-arz-en "الـ meeting بتاع الـ team هيبقى على Zoom"'


class TinyVocaNeuralEngine(TinyVocaEngine):
    """Options: ``threads`` (onnxruntime intra-op threads, 0 = auto)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._addressee: str | None = None

    @classmethod
    def after_pull(cls, spec: ModelSpec, model_dir: Path) -> None:
        espeak_arz.ensure_built(model_dir, spec.name)

    # ---- lifecycle -----------------------------------------------------------------------

    def _required(self) -> list[Path]:
        d = self.model_dir
        return [
            d / ONNX_FILE,
            d / "config.json",
            d / "code" / "tiny_voca" / "text.py",
            d / "code" / "arz_frontend" / "__init__.py",
            d / "code" / "dizione" / "__init__.py",
            d / "phonemizer" / "lexicon.tsv",
        ]

    def _load_front_end(self, espeak_root: Path) -> Any:
        """Import the model's front end from its folder (pinned with the weights)."""
        code = str(self.model_dir / "code")
        os.environ["ARZ_ESPEAK_ROOT"] = str(espeak_root)
        os.environ["DIZIONE_DATA"] = str(self.model_dir / "phonemizer")
        if code not in sys.path:
            sys.path.insert(0, code)
        spec = importlib.util.spec_from_file_location(
            TEXT_MODULE, self.model_dir / "code" / "tiny_voca" / "text.py"
        )
        assert spec is not None and spec.loader is not None
        text = importlib.util.module_from_spec(spec)
        sys.modules[TEXT_MODULE] = text
        spec.loader.exec_module(text)
        dizione = importlib.import_module("dizione")  # the model's copy, now on sys.path
        dizione.reset()
        return text

    def load(self) -> None:
        if self.loaded:
            return
        import json

        import onnxruntime as ort

        missing = [p for p in self._required() if not p.is_file()]
        if missing:
            log.error("missing model files: %s", ", ".join(map(str, missing)))
            raise ModelNotPulledError(self.spec.name)
        root = espeak_arz.ensure_built(self.model_dir, self.spec.name)
        config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.sample_rate = int(config.get("sample_rate", self.sample_rate))
        self.budget = int(config.get("max_tokens", 512)) - BUDGET_MARGIN
        self._front = self._load_front_end(root)

        threads = int(self.opts.get("threads") or 0) or min(4, os.cpu_count() or 1)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self._session = ort.InferenceSession(
            str(self.model_dir / ONNX_FILE), so, providers=["CPUExecutionProvider"]
        )
        self.loaded = True
        log.info("loaded %s (budget %d phonemes, %d threads)", self.spec.name, self.budget, threads)

    def unload(self) -> None:
        self._session = None
        if self._front is not None:
            self._front._g2p = None
            sys.modules.pop(TEXT_MODULE, None)
        self._front = None
        self.loaded = False

    # ---- synthesis -----------------------------------------------------------------------

    def resolve_voice(self, voice: str | None, warnings: list[str]) -> int:
        if voice is None and self.spec.default_voice is not None:
            return int(self.spec.default_voice)
        return super().resolve_voice(voice, warnings)

    def _phonemize(self, piece: str, case_endings: bool = True) -> Any | None:
        # The passage's addressee gender carries to sentences without a cue of their own.
        own = self._front.sentence_addressee(piece)
        try:
            return self._front.phonemize(piece, addressee=self._addressee if own is None else None)
        except self._front.NothingToPronounce:
            return None

    def _run(
        self, phones: Any, voice: int, speed: float, pitch_shift: float, pitch_range: float
    ) -> npt.NDArray[np.float32]:
        import numpy as np

        audio, _durations = self._session.run(
            None,
            {
                "tokens": np.array([phones.ids], dtype=np.int64),
                "stress": np.array([phones.stress], dtype=np.int64),
                "voice": np.array([voice], dtype=np.int64),
                "speed": np.array([speed], dtype=np.float32),
            },
        )
        return np.asarray(audio[0], dtype=np.float32).reshape(-1)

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
        if not text or not _SPEAKABLE.search(text):
            raise InvalidInputError("There is no Arabic or English text to read.", fix=EXAMPLE)
        text = unicodedata.normalize("NFC", text)
        self._addressee = self._front.passage_addressee(text)
        sentences = [
            arabic.ensure_final_punctuation(s.strip())
            for s in _SENTENCE_END.split(text)
            if s and s.strip()
        ]
        return sentences, self.resolve_voice(voice, warnings)

    def synthesize_stream(
        self, text: str, voice: str | None = None, speed: float = 1.0, **opts: Any
    ) -> Iterator[SpeechResult]:
        pitch = float(opts.get("pitch_shift") or 0.0)
        prange = float(opts.get("pitch_range") or 1.0)
        opts = {**opts, "pitch_shift": 0.0, "pitch_range": 1.0}
        warn = bool(pitch) or prange != 1.0
        for result in super().synthesize_stream(text, voice=voice, speed=speed, **opts):
            if warn:
                result.warnings.append(f"{self.spec.name} does not support pitch changes; ignored")
                warn = False
            yield result
