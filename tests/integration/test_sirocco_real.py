"""Real Sirocco-ASR-v1: TTS → STT round trip. Needs ``rawi[sirocco]``; skipped otherwise.

Downloads 4.3 GB and needs about 9 GB of memory on CPU (float32).
Run with: uv run pytest -m slow tests/integration/test_sirocco_real.py
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from rawi.engines.base import STTEngine
from rawi.engines.factory import create_engine
from rawi.engines.stt.sirocco import transformers_supports_sirocco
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
    if not extra_installed("sirocco") or not transformers_supports_sirocco():
        pytest.skip('needs rawi[sirocco]: pip install "rawi-speech[sirocco]"')
    local = store.pull(Registry.load().get("sirocco-asr"))
    e = create_engine(local.spec, local.path, "cpu")
    assert isinstance(e, STTEngine)
    e.load()
    yield e
    e.unload()


def test_round_trip(engine: STTEngine, spoken: tuple[object, int]) -> None:
    audio, sr = spoken
    result = engine.transcribe(audio, sr, language="ar")  # type: ignore[arg-type]
    score = cer(SENTENCE, result.text)
    print(f"sirocco-asr: {result.text!r} CER={score:.3f}")
    assert result.language == "ar"
    assert score < 0.25, (result.text, score)
