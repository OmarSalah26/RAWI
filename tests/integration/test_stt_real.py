"""Real STT and the TTS → STT round trip. Run with: uv run pytest -m slow

Cohere tests run only when HF_TOKEN is set (with the model terms accepted) and the
``rawi[cohere]`` extra is installed; otherwise they are skipped.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from rawi.engines.base import STTEngine
from rawi.engines.factory import create_engine
from rawi.engines.tts.tiny_voca import TinyVocaEngine
from rawi.registry.manifest import Registry
from rawi.registry.store import Store, extra_installed
from rawi.text.metrics import cer

pytestmark = pytest.mark.slow

SENTENCE = "مرحبا بكم في راوي، منصة الكلام العربي"


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> Store:
    return Store(tmp_path_factory.mktemp("models"), hf_token=os.environ.get("HF_TOKEN"))


@pytest.fixture(scope="module")
def spoken(store: Store) -> tuple[object, int]:
    local = store.pull(Registry.load().get("tiny-voca-ar"))
    tts = TinyVocaEngine(local.spec, local.path)
    result = tts.synthesize(SENTENCE)
    tts.unload()
    return result.audio, result.sample_rate


def _engine(store: Store, name: str) -> Iterator[STTEngine]:
    local = store.pull(Registry.load().get(name))
    engine = create_engine(local.spec, local.path, "auto")
    assert isinstance(engine, STTEngine)
    engine.load()
    yield engine
    engine.unload()


@pytest.fixture(scope="module")
def whisper(store: Store) -> Iterator[STTEngine]:
    yield from _engine(store, "whisper-turbo")


@pytest.fixture(scope="module")
def cohere_engine(store: Store) -> Iterator[STTEngine]:
    if not os.environ.get("HF_TOKEN") or not extra_installed("cohere"):
        pytest.skip("needs HF_TOKEN with accepted Cohere terms and rawi[cohere]")
    yield from _engine(store, "cohere-ar")


def _check_round_trip(engine: STTEngine, spoken: tuple[object, int]) -> None:
    audio, sr = spoken
    result = engine.transcribe(audio, sr, language="ar")  # type: ignore[arg-type]
    score = cer(SENTENCE, result.text)
    print(f"{engine.spec.name}: {result.text!r} CER={score:.3f}")
    assert score < 0.25, (result.text, score)


def test_round_trip_whisper(whisper: STTEngine, spoken: tuple[object, int]) -> None:
    _check_round_trip(whisper, spoken)


def test_whisper_returns_segments(whisper: STTEngine, spoken: tuple[object, int]) -> None:
    audio, sr = spoken
    result = whisper.transcribe(audio, sr, language="ar")  # type: ignore[arg-type]
    assert result.segments and result.segments[-1].end > 0


def test_round_trip_cohere(cohere_engine: STTEngine, spoken: tuple[object, int]) -> None:
    _check_round_trip(cohere_engine, spoken)


def test_cli_transcribes_file(
    isolated_env: Path, tmp_path: Path, spoken: tuple[object, int]
) -> None:
    from typer.testing import CliRunner

    from rawi.audio.io import encode_wav
    from rawi.cli import app

    audio, sr = spoken
    wav = tmp_path / "s.wav"
    wav.write_bytes(encode_wav(audio, sr))  # type: ignore[arg-type]
    r = CliRunner().invoke(app, ["run", "whisper-turbo", str(wav), "-y"])
    assert r.exit_code == 0, r.output
    # The pull's progress bars go to stderr; the transcript is the last stdout line.
    lines = [line for line in r.stdout.splitlines() if line.strip()]
    assert lines, r.output
    assert cer(SENTENCE, lines[-1]) < 0.25, r.output
