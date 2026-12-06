"""Real synthesis with the Arabic TTS Arena models and a round trip through whisper-turbo.

Each model needs its extra (``rawi[chatterbox]``, ``rawi[voxcpm]``, ``rawi[f5]``,
``rawi[kokoro]``, ``rawi[xtts]``, ``rawi[speecht5]``, ``rawi[omnivoice]``, ``rawi[mlx]``) and is
skipped without it. Choose models with ``RAWI_ARENA_MODELS``
(comma-separated; default: every Arena model whose extra is installed).

Run with: RAWI_ARENA_MODELS=nabra uv run pytest -m slow tests/integration/test_arena_tts_real.py
"""

from __future__ import annotations

import os
from collections.abc import Iterator

import numpy as np
import pytest

from rawi.engines.base import STTEngine, TTSEngine
from rawi.engines.factory import create_engine
from rawi.registry.manifest import Registry
from rawi.registry.store import Store, extra_installed
from rawi.text.metrics import cer

pytestmark = pytest.mark.slow

SENTENCE = "مرحبا بكم في راوي، منصة الكلام العربي"
ARENA = [
    "nabra",
    "silma-tts",
    "habibi-msa",
    "chatterbox-ar",
    "lahgtna",
    "voxcpm2",
    # non-commercial licenses
    "habibi",
    "arabic-f5",
    "fasih",
    "xtts-v2",
    "speecht5-ar",
    "omnivoice",
    # Apple Silicon only
    "voxtral-tts",
]
# Dialect, cloning and multilingual models are judged loosely: Whisper hears dialect as
# MSA-ish text, and the multilingual models have a foreign accent in Arabic.
MAX_CER = {
    "lahgtna": 0.6,
    "habibi-msa": 0.5,
    "habibi": 0.5,
    "xtts-v2": 0.5,
    "speecht5-ar": 0.5,
    "omnivoice": 0.5,
    "voxtral-tts": 0.5,
}


def _selected() -> list[str]:
    wanted = os.environ.get("RAWI_ARENA_MODELS", "")
    return [m.strip() for m in wanted.split(",") if m.strip()] or ARENA


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> Store:
    return Store(tmp_path_factory.mktemp("models"))


@pytest.fixture(scope="module")
def stt(store: Store) -> Iterator[STTEngine]:
    local = store.pull(Registry.load().get("whisper-turbo"))
    engine = create_engine(local.spec, local.path, "cpu")
    assert isinstance(engine, STTEngine)
    yield engine
    engine.unload()


@pytest.mark.parametrize("name", _selected())
def test_round_trip(name: str, store: Store, request: pytest.FixtureRequest) -> None:
    spec = Registry.load().get(name)
    if spec.requires_extra and not extra_installed(spec.requires_extra):
        pytest.skip(f'needs pip install "rawi-speech[{spec.requires_extra}]"')
    stt: STTEngine = request.getfixturevalue("stt")  # pulled only when a model runs
    local = store.pull(spec)
    tts = create_engine(local.spec, local.path, "cpu")
    assert isinstance(tts, TTSEngine)
    try:
        result = tts.synthesize(SENTENCE, seed=0)
    finally:
        tts.unload()
    assert result.sample_rate == spec.sample_rate
    assert 1.0 < result.duration_s < 20.0
    assert not np.isnan(result.audio).any()
    assert float(np.abs(result.audio).max()) > 0.01  # not silence
    text = stt.transcribe(result.audio, result.sample_rate, language="ar").text
    score = cer(SENTENCE, text)
    print(f"{name} → whisper-turbo: {text!r} CER={score:.3f}")
    assert score < MAX_CER.get(name, 0.35), (text, score)
    store.remove(name)  # free disk for the next model
