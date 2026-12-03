"""Engine interfaces. Engines are synchronous and framework-free: numpy in, dataclasses out.

Keep FastAPI and other server types out of engines so they could later run out of process.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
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

    @property
    def memory_estimate_mb(self) -> int:
        return self.spec.size_mb or 0


class TTSEngine(Engine):
    @abstractmethod
    def synthesize(
        self, text: str, voice: str | None = None, speed: float = 1.0, **opts: Any
    ) -> SpeechResult: ...

    def synthesize_stream(
        self, text: str, voice: str | None = None, speed: float = 1.0, **opts: Any
    ) -> Iterator[SpeechResult]:
        """Default: one chunk for the whole text. Engines override with per-sentence chunks."""
        yield self.synthesize(text, voice=voice, speed=speed, **opts)


class STTEngine(Engine):
    @abstractmethod
    def transcribe(
        self,
        audio: npt.NDArray[np.float32],
        sample_rate: int,
        language: str | None = "ar",
        **opts: Any,
    ) -> TranscriptResult: ...
