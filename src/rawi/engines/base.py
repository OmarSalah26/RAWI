"""Engine interfaces. Engines are synchronous and framework-free: numpy in, dataclasses out.

Keep FastAPI and other server types out of engines so they could later run out of process.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Generator, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

    from rawi.registry.manifest import ModelSpec


@dataclass
class SpeechResult:
    audio: npt.NDArray[np.float32]  # mono, range [-1, 1]
    sample_rate: int
    warnings: list[str] = field(default_factory=list)

    @property
    def duration_s(self) -> float:
        return len(self.audio) / self.sample_rate


@dataclass
class Segment:
    start: float
    end: float
    text: str


@dataclass
class TranscriptResult:
    text: str
    language: str
    duration_s: float
    segments: list[Segment] | None = None
    #: Extra per-piece annotations from models that give them (EgyTalk-AURA's audio_analysis:
    #: speakers, emotion, noise, ...), one dict per piece of at most 30 s.
    analysis: list[dict[str, Any]] | None = None


class Engine(ABC):
    def __init__(self, spec: ModelSpec, model_dir: Path, device: str = "auto", **opts: Any) -> None:
        self.spec = spec
        self.model_dir = model_dir
        self.device = device
        self.opts = opts
        self.loaded = False

    @abstractmethod
    def load(self) -> None: ...

    @abstractmethod
    def unload(self) -> None: ...

    @classmethod
    def after_pull(cls, spec: ModelSpec, model_dir: Path) -> None:
        """One-time setup after ``rawi pull`` downloads the files (e.g. compiling a helper)."""
        return None

    @property
    def memory_estimate_mb(self) -> int:
        return self.spec.size_mb or 0


#: Default pauses between streamed pieces (seconds): after a sentence, and after a clause.
SENTENCE_PAUSE_S = 0.12
CLAUSE_PAUSE_S = 0.06


def stream_pieces(
    sentences: Iterable[str],
    render: Callable[[str], npt.NDArray[np.float32]],
    sample_rate: int | Callable[[], int],
    warnings: list[str],
    *,
    sentence_pause_s: float = SENTENCE_PAUSE_S,
    clause_pause_s: float | None = None,
    split_clauses: bool = True,
) -> Generator[SpeechResult, None, bool]:
    """Render text piece by piece and yield each piece's audio as soon as it is ready.

    Each sentence is one piece; with ``split_clauses`` a sentence longer than
    ``arabic.CLAUSE_SPLIT_CHARS`` is cut at commas into several pieces, so the first audio comes
    after one short clause. The pause after a piece (``sentence_pause_s`` after a sentence,
    ``clause_pause_s`` after a clause, default half the sentence pause) is put in front of the
    *next* piece that has audio, so there is never a pause at the very end and a piece with
    nothing to say adds no silence. ``render`` may return an empty array for such a piece.

    Every result carries the warnings added to ``warnings`` since the previous result. Returns
    whether any audio was produced (``produced = yield from stream_pieces(...)``).
    """
    import numpy as np

    from rawi.text import arabic

    rate = sample_rate if callable(sample_rate) else (lambda: sample_rate)
    if clause_pause_s is None:
        clause_pause_s = sentence_pause_s / 2
    sent = 0
    pending = 0.0
    produced = False
    for sentence in sentences:
        pieces = arabic.split_clauses(sentence) if split_clauses else [sentence.strip()]
        for i, piece in enumerate(p for p in pieces if p):
            audio = np.asarray(render(piece), dtype=np.float32).reshape(-1)
            pause = sentence_pause_s if i == len(pieces) - 1 else clause_pause_s
            if not audio.size:
                continue
            if produced and pending > 0:
                silence = np.zeros(round(pending * rate()), dtype=np.float32)
                audio = np.concatenate([silence, audio])
            produced = True
            pending = pause
            new, sent = warnings[sent:], len(warnings)
            yield SpeechResult(audio, rate(), list(new))
    return produced


class TTSEngine(Engine):
    @abstractmethod
    def synthesize(
        self, text: str, voice: str | None = None, speed: float = 1.0, **opts: Any
    ) -> SpeechResult: ...

    def synthesize_stream(
        self, text: str, voice: str | None = None, speed: float = 1.0, **opts: Any
    ) -> Iterator[SpeechResult]:
        """Stream for engines without their own streaming: split, then synthesize piece by piece.

        The text is split into sentences (long ones at commas, see ``stream_pieces``) and each
        piece goes through ``synthesize`` on its own, so the first audio is ready after one
        piece instead of the whole text. Engines that can do better override this.
        """
        from rawi.errors import InvalidInputError
        from rawi.text import arabic

        sentences = arabic.split_sentences(text)
        if not sentences:
            yield self.synthesize(text, voice=voice, speed=speed, **opts)
            return
        warnings: list[str] = []
        rate = [int(getattr(self, "sample_rate", 0) or self.spec.sample_rate or 24000)]

        def render(piece: str) -> npt.NDArray[np.float32]:
            result = self.synthesize(piece, voice=voice, speed=speed, **opts)
            rate[0] = result.sample_rate
            warnings.extend(w for w in result.warnings if w not in warnings)
            return result.audio

        # The sample rate is known once the first piece is rendered.
        gen = stream_pieces(
            sentences,
            render,
            lambda: rate[0],
            warnings,
            split_clauses=bool(opts.pop("split_clauses", True)),
        )
        produced = yield from gen
        if not produced:
            raise InvalidInputError(
                "The model produced no audio for this text.",
                fix=f'rawi run {self.spec.name} "مرحبا بكم"',
            )


class STTEngine(Engine):
    @abstractmethod
    def transcribe(
        self,
        audio: npt.NDArray[np.float32],
        sample_rate: int,
        language: str | None = "ar",
        **opts: Any,
    ) -> TranscriptResult: ...
