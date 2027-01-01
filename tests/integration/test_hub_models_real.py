"""Real downloads of the second batch of Hugging Face models (tiny-voca v2.1, Saudi tiny-voca,
dialectal Whisper, code-switching tiny-voca), each checked with a TTS → STT round trip.

Run with: uv run pytest -m slow tests/integration/test_hub_models_real.py
"""

from __future__ import annotations

import pytest

from rawi.engines.base import STTEngine, TTSEngine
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


def _tts(store: Store, name: str) -> TinyVocaEngine:
    local = store.pull(Registry.load().get(name))
    e = TinyVocaEngine(local.spec, local.path)
    e.load()
    return e


def _stt(store: Store, name: str) -> STTEngine:
    local = store.pull(Registry.load().get(name))
    e = create_engine(local.spec, local.path, "auto")
    assert isinstance(e, STTEngine)
    return e


@pytest.fixture(scope="module")
def whisper(store: Store) -> STTEngine:
    return _stt(store, "whisper-turbo")


def test_v2_every_voice(store: Store, whisper: STTEngine) -> None:
    tts = _tts(store, "tiny-voca-ar-v2")
    for v in tts.spec.voices:
        result = tts.synthesize(SENTENCE, voice=v.name)
        assert result.warnings == [] and result.duration_s > 1.0
        text = whisper.transcribe(result.audio, result.sample_rate, language="ar").text
        score = cer(SENTENCE, text)
        print(f"tiny-voca-ar-v2/{v.name} → whisper-turbo: {text!r} CER={score:.3f}")
        assert score < 0.35, (v.name, text, score)


def test_saudi_round_trip(store: Store, whisper: STTEngine) -> None:
    tts = _tts(store, "tiny-voca-saudi")
    result = tts.synthesize(SENTENCE)
    assert result.duration_s > 1.0
    text = whisper.transcribe(result.audio, result.sample_rate, language="ar").text
    score = cer(SENTENCE, text)
    print(f"tiny-voca-saudi → whisper-turbo: {text!r} CER={score:.3f}")
    assert score < 0.4, (text, score)  # dialect reading, so a looser bound


def test_whisper_dialectal_round_trip(store: Store) -> None:
    result = _tts(store, "tiny-voca-ar").synthesize(SENTENCE)
    stt = _stt(store, "whisper-dialectal")
    text = stt.transcribe(result.audio, result.sample_rate, language="ar").text
    score = cer(SENTENCE, text)
    print(f"tiny-voca-ar → whisper-dialectal: {text!r} CER={score:.3f}")
    assert score < 0.3, (text, score)


CS_SENTENCE = "اجتماع الـ team سيكون غدا على Zoom."


def test_code_switching_round_trip(store: Store, whisper: STTEngine) -> None:
    local = store.pull(Registry.load().get("tiny-voca-ar-en"))
    tts = create_engine(local.spec, local.path, "auto")
    assert isinstance(tts, TTSEngine)
    tts.load()
    for voice in ("arcs_male", "arcs_female"):
        result = tts.synthesize(CS_SENTENCE, voice=voice)
        assert result.warnings == [] and result.duration_s > 1.0
        text = whisper.transcribe(result.audio, result.sample_rate).text  # mixed: no language
        print(f"tiny-voca-ar-en/{voice} → whisper-turbo: {text!r}")
        assert "zoom" in text.lower() or "زوم" in text, (voice, text)


ARZ_CS_SENTENCE = "الـ meeting بتاع الـ team هيبقى بكرة على Zoom."


def test_egyptian_code_switching_round_trip(store: Store, whisper: STTEngine) -> None:
    # rawi pull compiles the model's espeak-ng fork (needs CMake and a C compiler).
    local = store.pull(Registry.load().get("tiny-voca-arz-en"))
    tts = create_engine(local.spec, local.path, "auto")
    assert isinstance(tts, TTSEngine)
    tts.load()
    for voice in ("arzcs_female", "arzcs_male"):
        result = tts.synthesize(ARZ_CS_SENTENCE, voice=voice)
        assert result.warnings == [] and result.duration_s > 1.0
        text = whisper.transcribe(result.audio, result.sample_rate).text  # mixed: no language
        print(f"tiny-voca-arz-en/{voice} → whisper-turbo: {text!r}")
        assert "zoom" in text.lower() or "زوم" in text, (voice, text)
    tts.unload()
