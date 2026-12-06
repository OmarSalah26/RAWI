"""Real Qwen3-ASR: TTS → STT round trip. Needs ``rawi[qwen]``; skipped otherwise.

Run with: uv run pytest -m slow tests/integration/test_qwen3_real.py
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from rawi.engines.base import STTEngine
from rawi.engines.factory import create_engine
from rawi.engines.stt.qwen3 import transformers_supports_qwen3
from rawi.engines.tts.tiny_voca import TinyVocaEngine
from rawi.registry.manifest import Registry
from rawi.registry.store import Store, extra_installed
from rawi.text.metrics import cer

pytestmark = pytest.mark.slow

SENTENCE = "مرحبا بكم في راوي، منصة الكلام العربي"


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> Store:
    return Store(tmp_path_factory.mktemp("models"))


@pytest.fixture(scope="module")
def spoken(store: Store) -> tuple[object, int]:
    local = store.pull(Registry.load().get("tiny-voca-ar"))
    tts = TinyVocaEngine(local.spec, local.path)
    result = tts.synthesize(SENTENCE)
    tts.unload()
    return result.audio, result.sample_rate


@pytest.fixture(scope="module")
def engine(store: Store) -> Iterator[STTEngine]:
    if not extra_installed("qwen") or not transformers_supports_qwen3():
        pytest.skip('needs rawi[qwen]: pip install "rawi-speech[qwen]"')
    local = store.pull(Registry.load().get("qwen3-asr"))
    e = create_engine(local.spec, local.path, "cpu")
    assert isinstance(e, STTEngine)
    e.load()
    yield e
    e.unload()


def test_round_trip_forced_arabic(engine: STTEngine, spoken: tuple[object, int]) -> None:
    audio, sr = spoken
    result = engine.transcribe(audio, sr, language="ar")  # type: ignore[arg-type]
    score = cer(SENTENCE, result.text)
    print(f"qwen3-asr: {result.text!r} CER={score:.3f}")
    assert score < 0.25, (result.text, score)


def test_detects_arabic(engine: STTEngine, spoken: tuple[object, int]) -> None:
    audio, sr = spoken
    result = engine.transcribe(audio, sr, language="auto")  # type: ignore[arg-type]
    assert result.language == "ar", result
