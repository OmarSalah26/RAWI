"""Real downloads of the Open Universal Arabic ASR Leaderboard models, each checked with a
TTS → STT round trip (tiny-voca-ar speaks, the model transcribes, CER is measured).

Each model needs its extra (``rawi[qwen]``, ``rawi[audar]``, ``rawi[ctc]``,
``rawi[speechbrain]``, ``rawi[cohere]`` with ``HF_TOKEN`` for the gated Cohere models) and is
skipped without it. Choose models with ``RAWI_ASR_MODELS`` (comma-separated; default: every
model below whose extra is installed). Each model's folder is deleted after its test so CI
runners do not run out of disk.

Run with:
  RAWI_ASR_MODELS=hubert-ar uv run pytest -m slow tests/integration/test_leaderboard_asr_real.py
"""

from __future__ import annotations

import os

import pytest

from rawi.engines.base import STTEngine
from rawi.engines.factory import create_engine
from rawi.engines.tts.tiny_voca import TinyVocaEngine
from rawi.errors import GatedModelError
from rawi.registry.manifest import Registry
from rawi.registry.store import Store, extra_installed
from rawi.text.metrics import cer

pytestmark = pytest.mark.slow

SENTENCE = "مرحبا بكم في راوي، منصة الكلام العربي"
MODELS = [
    "whisper-large-v2",
    "whisper-large-v1",
    "qwen3-asr-0.6b",
    "cohere-transcribe",
    "sygma-ar",
    "audar-turbo",
    "audar-flash",
    "hubert-ar",
    "speechbrain-ar",
    "w2v-bert-ar",
    "wav2vec2-xlsr-ar",
    "mms-1b-all",
]
# The weakest leaderboard models (plain CTC, no language model) are judged loosely.
MAX_CER = {
    "hubert-ar": 0.4,
    "speechbrain-ar": 0.5,
    "w2v-bert-ar": 0.5,
    "wav2vec2-xlsr-ar": 0.5,
    "mms-1b-all": 0.5,
}


def _selected() -> list[str]:
    wanted = os.environ.get("RAWI_ASR_MODELS", "")
    return [m.strip() for m in wanted.split(",") if m.strip()] or MODELS


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> Store:
    return Store(tmp_path_factory.mktemp("models"), hf_token=os.environ.get("HF_TOKEN") or None)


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
        pytest.skip(f'needs rawi[{spec.requires_extra}]: pip install "rawi[{spec.requires_extra}]"')
    if spec.gated and not os.environ.get("HF_TOKEN"):
        pytest.skip(f"{name} is gated: set HF_TOKEN and accept the terms on huggingface.co")
    try:
        local = store.pull(spec)
    except GatedModelError as exc:  # the token has not accepted this model's terms
        pytest.skip(str(exc))
    try:
        engine = create_engine(local.spec, local.path, "cpu")
        assert isinstance(engine, STTEngine)
        audio, sr = spoken
        result = engine.transcribe(audio, sr, language="ar")  # type: ignore[arg-type]
        engine.unload()
        score = cer(SENTENCE, result.text)
        print(f"tiny-voca-ar → {name}: {result.text!r} CER={score:.3f}")
        assert score < MAX_CER.get(name, 0.3), (result.text, score)
    finally:
        store.remove(name)
