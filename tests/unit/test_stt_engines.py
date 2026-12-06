from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from rawi.engines.stt import cohere, faster_whisper
from rawi.engines.stt.cohere import CohereAsrEngine, candidate_devices
from rawi.engines.stt.faster_whisper import FasterWhisperEngine
from rawi.errors import InvalidInputError, MissingExtraError, ModelNotPulledError
from rawi.registry.manifest import Registry

REG = Registry.load()


def _speech(sr: int = 16000) -> np.ndarray:
    t = np.arange(sr * 2) / sr
    return (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


class FakeWhisper:
    def __init__(self) -> None:
        self.kwargs: dict[str, Any] = {}

    def transcribe(self, audio: np.ndarray, **kw: Any) -> tuple[Any, Any]:
        self.kwargs = kw
        segs = [
            SimpleNamespace(start=0.0, end=1.0, text=" مرحبا "),
            SimpleNamespace(start=1.0, end=2.0, text="بكم"),
        ]
        return iter(segs), SimpleNamespace(language="ar")


def test_whisper_transcribe_joins_segments(tmp_path: Path) -> None:
    e = FasterWhisperEngine(REG.get("whisper-turbo"), tmp_path)
    fake = FakeWhisper()
    e._model, e.loaded = fake, True
    r = e.transcribe(_speech(24000), 24000, language="ar", prompt="سياق")
    assert r.text == "مرحبا بكم"
    assert r.language == "ar"
    assert r.segments and r.segments[1].start == 1.0
    assert abs(r.duration_s - 2.0) < 0.01
    assert fake.kwargs["language"] == "ar" and fake.kwargs["initial_prompt"] == "سياق"


def test_whisper_auto_language_and_silence(tmp_path: Path) -> None:
    e = FasterWhisperEngine(REG.get("whisper-turbo"), tmp_path)
    fake = FakeWhisper()
    e._model, e.loaded = fake, True
    e.transcribe(_speech(), 16000, language=None)
    assert fake.kwargs["language"] is None
    fake.kwargs = {}
    r = e.transcribe(np.zeros(16000, dtype=np.float32), 16000)
    assert r.text == "" and fake.kwargs == {}  # model not called on silence


def test_whisper_not_pulled(tmp_path: Path) -> None:
    with pytest.raises(ModelNotPulledError):
        FasterWhisperEngine(REG.get("whisper-turbo"), tmp_path).load()


def test_whisper_load_uses_cpu_int8(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import faster_whisper as fw

    seen: dict[str, Any] = {}

    def fake_model(path: str, **kw: Any) -> Any:
        seen.update(kw, path=path)
        return FakeWhisper()

    monkeypatch.setattr(fw, "WhisperModel", fake_model)
    (tmp_path / "model.bin").write_bytes(b"")
    e = FasterWhisperEngine(REG.get("whisper-turbo"), tmp_path, device="mps", threads=2)
    e.load()
    assert seen["device"] == "cpu" and seen["compute_type"] == "int8" and seen["cpu_threads"] == 2
    assert faster_whisper.SAMPLE_RATE == 16000


@pytest.mark.parametrize(
    ("requested", "cuda", "mps", "expected"),
    [
        ("auto", False, True, ["mps", "cpu"]),
        ("auto", True, False, ["cuda", "cpu"]),
        ("auto", False, False, ["cpu"]),
        ("mps", False, False, ["cpu"]),
        ("cpu", True, True, ["cpu"]),
    ],
)
def test_cohere_device_order(requested: str, cuda: bool, mps: bool, expected: list[str]) -> None:
    assert candidate_devices(requested, cuda, mps) == expected


def test_cohere_missing_extra(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cohere, "extra_installed", lambda extra: False)
    with pytest.raises(MissingExtraError) as info:
        CohereAsrEngine(REG.get("cohere-ar"), tmp_path).load()
    assert info.value.fix == 'pip install "rawi-speech[cohere]"'


def test_cohere_language_check_and_silence(tmp_path: Path) -> None:
    e = CohereAsrEngine(REG.get("cohere-ar"), tmp_path)
    with pytest.raises(InvalidInputError, match="ar, en"):
        e.transcribe(_speech(), 16000, language="fr")
    e.loaded = True  # skip real loading; silence must short-circuit before the model
    r = e.transcribe(np.zeros(16000, dtype=np.float32), 16000, language=None)
    assert r.text == "" and r.language == "ar"


def test_cohere_transcribe_calls_generate(tmp_path: Path) -> None:
    e = CohereAsrEngine(REG.get("cohere-ar"), tmp_path)
    calls: list[tuple[str, int]] = []

    def fake_generate(audio: np.ndarray, language: str, max_new_tokens: int) -> str:
        calls.append((language, max_new_tokens))
        return "مرحبا بكم"

    e._generate = fake_generate  # type: ignore[method-assign]
    e.loaded = True
    r = e.transcribe(_speech(), 16000)
    assert r.text == "مرحبا بكم" and calls == [("ar", 256)]
