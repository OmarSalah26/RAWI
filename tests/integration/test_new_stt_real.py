"""Real downloads of the STT models added 2026-12-09 and 2026-12-10 (Cohere Transcribe 2 and
2 Nano, EgyTalk-AURA-v1), each checked with a TTS → STT round trip (tiny-voca-ar speaks MSA, the
model transcribes, CER is measured; the bound is loose because EgyTalk-AURA is tuned for dialect).

Needs ``rawi[cohere]`` (transformers >= 5.27) or ``rawi[aura]``; a model is skipped without
its extra. Choose models with ``RAWI_NEW_STT_MODELS`` (comma-separated). Each model's folder is
deleted after its test.

EgyTalk-AURA is 8B parameters (about 16 GB in bfloat16): run it on a GPU or a machine with
more than 20 GB of free memory. CI runs Cohere Transcribe 2 and 2 Nano.

Run with: uv run pytest -m slow tests/integration/test_new_stt_real.py
"""

from __future__ import annotations

import os

import pytest

from rawi.engines.base import STTEngine
from rawi.engines.factory import create_engine
from rawi.engines.tts.tiny_voca import TinyVocaEngine
from rawi.registry.manifest import Registry
from rawi.registry.store import Store, extra_installed
from rawi.text.metrics import cer

pytestmark = pytest.mark.slow

SENTENCE = "مرحبا بكم في راوي، منصة الكلام العربي"
MODELS = ["cohere-transcribe-2", "cohere-transcribe-2-nano", "egytalk-aura"]
MAX_CER = 0.4


def _selected() -> list[str]:
    wanted = os.environ.get("RAWI_NEW_STT_MODELS", "")
    return [m.strip() for m in wanted.split(",") if m.strip()] or MODELS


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


@pytest.mark.parametrize("name", _selected())
def test_round_trip(name: str, store: Store, spoken: tuple[object, int]) -> None:
    spec = Registry.load().get(name)
    if spec.requires_extra and not extra_installed(spec.requires_extra):
        message = f'needs pip install "rawi-speech[{spec.requires_extra}]"'
        if os.environ.get("RAWI_NEW_STT_MODELS"):
            pytest.fail(message)  # asked for by name (CI): a skip would look like a pass
        pytest.skip(message)
    local = store.pull(spec)
    try:
        engine = create_engine(local.spec, local.path, "cpu")
        assert isinstance(engine, STTEngine)
        audio, sr = spoken
        result = engine.transcribe(audio, sr, language="ar")  # type: ignore[arg-type]
        engine.unload()
        score = cer(SENTENCE, result.text)
        print(f"tiny-voca-ar → {name}: {result.text!r} CER={score:.3f}")
        assert score < MAX_CER, (result.text, score)
    finally:
        store.remove(name)
