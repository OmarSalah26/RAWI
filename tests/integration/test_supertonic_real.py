"""Real Supertonic 3 synthesis and a round trip through whisper-turbo.

Run with: uv run pytest -m slow tests/integration/test_supertonic_real.py
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest

from rawi.engines.base import STTEngine
from rawi.engines.factory import create_engine
from rawi.engines.tts.supertonic import SupertonicEngine
from rawi.registry.manifest import Registry
from rawi.registry.store import Store
from rawi.text.metrics import cer

pytestmark = pytest.mark.slow

SENTENCE = "مرحبا بكم في راوي، منصة الكلام العربي"


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> Store:
    return Store(tmp_path_factory.mktemp("models"))


@pytest.fixture(scope="module")
def engine(store: Store) -> Iterator[SupertonicEngine]:
    local = store.pull(Registry.load().get("supertonic-3"))
    e = SupertonicEngine(local.spec, local.path)
    e.load()
    yield e
    e.unload()


def test_short_sentence(engine: SupertonicEngine) -> None:
    result = engine.synthesize(SENTENCE, seed=0)
    assert result.sample_rate == 44100
    assert 1.0 < result.duration_s < 10.0
    assert not np.isnan(result.audio).any()
    assert float(np.abs(result.audio).max()) > 0.01  # not silence


def test_every_voice_loads(engine: SupertonicEngine) -> None:
    for v in engine.spec.voices:
        result = engine.synthesize("مرحبا", voice=v.id, steps=2, seed=0)
        assert result.warnings == [] and result.duration_s > 0.2


def test_round_trip_whisper(engine: SupertonicEngine, store: Store) -> None:
    result = engine.synthesize(SENTENCE, seed=0)
    local = store.pull(Registry.load().get("whisper-turbo"))
    stt = create_engine(local.spec, local.path, "auto")
    assert isinstance(stt, STTEngine)
    text = stt.transcribe(result.audio, result.sample_rate, language="ar").text
    score = cer(SENTENCE, text)
    print(f"supertonic-3 → whisper-turbo: {text!r} CER={score:.3f}")
    assert score < 0.25, (text, score)
