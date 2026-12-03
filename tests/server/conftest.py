"""Shared fixtures for server/manager tests: fake engines over a fake pulled store."""

from __future__ import annotations

import io
import json
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
import soundfile as sf

from rawi.config import Settings
from rawi.engines.base import (
    Engine,
    Segment,
    SpeechResult,
    STTEngine,
    TranscriptResult,
    TTSEngine,
)
from rawi.errors import InvalidInputError
from rawi.manager import ModelManager
from rawi.registry.manifest import ModelSpec, Registry
from rawi.registry.store import METADATA_FILE, Store

SR = 24000


class FakeTTS(TTSEngine):
    loads = 0
    unloads = 0

    def load(self) -> None:
        type(self).loads += 1
        self.loaded = True

    def unload(self) -> None:
        type(self).unloads += 1
        self.loaded = False

    @property
    def sample_rate(self) -> int:
        return SR

    def synthesize(
        self, text: str, voice: str | None = None, speed: float = 1.0, **opts: Any
    ) -> SpeechResult:
        return next(iter(self.synthesize_stream(text, voice, speed, **opts)))

    def synthesize_stream(
        self, text: str, voice: str | None = None, speed: float = 1.0, **opts: Any
    ) -> Iterator[SpeechResult]:
        if not any("؀" <= c <= "ۿ" for c in text):
            raise InvalidInputError("No Arabic text.", fix="Send Arabic text")
        warnings = [f"Voice '{voice}' is not available; using 'default'."] if voice else []
        for _sentence in text.split("."):
            yield SpeechResult(np.full(SR // 10, 0.1, dtype=np.float32), SR, warnings)


class FakeSTT(STTEngine):
    loads = 0
    unloads = 0
    last_opts: ClassVar[dict[str, Any]] = {}

    def load(self) -> None:
        type(self).loads += 1
        self.loaded = True

    def unload(self) -> None:
        type(self).unloads += 1
        self.loaded = False

    def transcribe(
        self, audio: Any, sample_rate: int, language: str | None = "ar", **opts: Any
    ) -> TranscriptResult:
        type(self).last_opts = {"language": language, "sample_rate": sample_rate, **opts}
        dur = len(audio) / sample_rate
        return TranscriptResult(
            "مرحبا بكم", language or "ar", dur, [Segment(0.0, dur, "مرحبا بكم")]
        )


class SlowEngine(FakeTTS):
    """load() blocks until released, to test concurrent first requests."""

    gate = threading.Event()

    def load(self) -> None:
        self.gate.wait(5)
        super().load()


def fake_factory(spec: ModelSpec, model_dir: Path, device: str = "auto", **kw: Any) -> Engine:
    cls = {"tts": FakeTTS, "stt": FakeSTT}[spec.task]
    return cls(spec, model_dir, device, **kw)


def mark_pulled(store: Store, spec: ModelSpec) -> None:
    path = store.path(spec.name)
    path.mkdir(parents=True, exist_ok=True)
    (path / METADATA_FILE).write_text(
        json.dumps(
            {
                "spec": spec.model_dump(mode="json"),
                "resolved_revision": "abc",
                "size_bytes": 1,
                "pulled_at": "2026-12-03T00:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


@pytest.fixture(autouse=True)
def _reset_counters() -> None:
    for cls in (FakeTTS, FakeSTT):
        cls.loads = cls.unloads = 0
    FakeSTT.last_opts = {}


@pytest.fixture
def registry() -> Registry:
    return Registry.load(None)


@pytest.fixture
def store(tmp_path: Path, registry: Registry) -> Store:
    s = Store(tmp_path / "models")
    for name in ("tiny-voca-ar", "whisper-turbo", "whisper-small"):
        mark_pulled(s, registry.get(name))
    return s


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def manager(registry: Registry, store: Store, clock: Clock) -> ModelManager:
    return ModelManager(registry, store, fake_factory, max_loaded=2, clock=clock)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(home=tmp_path, api_key=None, hf_token=None)


def wav_bytes(seconds: float = 1.0, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    t = np.arange(int(seconds * sr)) / sr
    sf.write(buf, (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), sr, format="WAV")
    return buf.getvalue()
