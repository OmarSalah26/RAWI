"""Real TinyASR: pull, TTS → STT round trip, word timing and a long recording.

Run with: uv run pytest -m slow tests/integration/test_tinyasr_real.py
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest

from rawi.engines.base import SpeechResult, STTEngine
from rawi.engines.factory import create_engine
from rawi.engines.tts.tiny_voca import TinyVocaEngine
from rawi.registry.manifest import Registry
from rawi.registry.store import Store
from rawi.text.metrics import cer

pytestmark = pytest.mark.slow

SENTENCE = "مرحبا بكم في راوي، منصة الكلام العربي"


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> Store:
    return Store(tmp_path_factory.mktemp("models"))


@pytest.fixture(scope="module")
def spoken(store: Store) -> SpeechResult:
    local = store.pull(Registry.load().get("tiny-voca-ar"))
    tts = TinyVocaEngine(local.spec, local.path)
    result = tts.synthesize(SENTENCE)
    tts.unload()
    return result


@pytest.fixture(scope="module")
def engine(store: Store) -> Iterator[STTEngine]:
    local = store.pull(Registry.load().get("tinyasr-ar"))
    engine = create_engine(local.spec, local.path)
    assert isinstance(engine, STTEngine)
    engine.load()
    yield engine
    engine.unload()


@pytest.mark.parametrize("language", ["ar", "ar-EG"])
def test_round_trip(engine: STTEngine, spoken: SpeechResult, language: str) -> None:
    result = engine.transcribe(spoken.audio, spoken.sample_rate, language=language)
    score = cer(SENTENCE, result.text)
    print(f"tinyasr-ar ({language}): {result.text!r} CER={score:.3f}")
    assert score < 0.25, (result.text, score)
    assert result.segments
    assert 0 <= result.segments[0].start < result.segments[-1].end <= result.duration_s + 0.5


def test_long_audio_and_times(engine: STTEngine, spoken: SpeechResult) -> None:
    gap = np.zeros(2 * spoken.sample_rate, dtype=np.float32)
    audio = np.concatenate([gap, *[spoken.audio, gap] * 8])
    result = engine.transcribe(audio, spoken.sample_rate)
    score = cer(" ".join([SENTENCE] * 8), result.text)
    print(f"tinyasr-ar long: {result.duration_s:.0f} s, CER={score:.3f}")
    assert score < 0.25, (result.text, score)
    assert result.segments and result.segments[0].start > 1.5  # leading silence is counted
