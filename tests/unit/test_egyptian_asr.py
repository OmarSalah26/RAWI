"""Fast tests for the Egyptian Arabic STT models and their engines (no torch, no weights)."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from rawi.engines.factory import engine_class
from rawi.engines.stt import torch_base
from rawi.engines.stt.nemo_asr import NemoAsrEngine, hypothesis_text
from rawi.engines.stt.qwen_asr_pkg import QwenAsrPackageEngine
from rawi.errors import InvalidInputError, MissingExtraError, ModelNotPulledError
from rawi.registry.manifest import EXTRA_MODULES, Registry

REG = Registry.load()
SR = 16000
MODELS = {"qwencleo-asr": QwenAsrPackageEngine, "egytalk-asr": NemoAsrEngine}


def _speech(seconds: float = 1.0) -> np.ndarray:
    rng = np.random.default_rng(0)
    return (0.3 * rng.standard_normal(int(seconds * SR))).astype(np.float32)


@pytest.mark.parametrize("name", sorted(MODELS))
def test_manifest_entries(name: str) -> None:
    spec = REG.get(name)
    cls = MODELS[name]
    assert spec.task == "stt" and engine_class(spec.engine) is cls
    assert re.fullmatch(r"[0-9a-f]{40}", spec.revision), "pin a commit SHA"
    assert spec.requires_extra == cls.EXTRA and spec.requires_extra in EXTRA_MODULES
    assert spec.license and "egyptian" in spec.dialects and "ar" in spec.languages


@pytest.mark.parametrize("name", sorted(MODELS))
def test_missing_extra(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch_base, "extra_installed", lambda extra: False)
    spec = REG.get(name)
    with pytest.raises(MissingExtraError) as info:
        engine_class(spec.engine)(spec, tmp_path).load()
    assert info.value.fix == f'pip install "rawi-speech[{spec.requires_extra}]"'


@pytest.mark.parametrize("name", sorted(MODELS))
def test_not_pulled(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch_base, "extra_installed", lambda extra: True)
    spec = REG.get(name)
    with pytest.raises(ModelNotPulledError):
        engine_class(spec.engine)(spec, tmp_path).load()


class FakeQwenAsr:
    def __init__(self) -> None:
        self.calls: list[tuple[int, int, str | None]] = []

    def transcribe(self, audio: tuple[np.ndarray, int], language: str | None) -> list[Any]:
        self.calls.append((len(audio[0]), audio[1], language))
        return [SimpleNamespace(text="الـ meeting بكرة", language=language or "Arabic")]


def test_qwencleo_forces_arabic_by_name(tmp_path: Path) -> None:
    e = QwenAsrPackageEngine(REG.get("qwencleo-asr"), tmp_path)
    fake = FakeQwenAsr()
    e._model, e.loaded = fake, True
    result = e.transcribe(_speech(), SR, language="ar")
    assert fake.calls == [(SR, SR, "Arabic")]
    assert result.text == "الـ meeting بكرة" and result.language == "ar"


def test_qwencleo_auto_language(tmp_path: Path) -> None:
    e = QwenAsrPackageEngine(REG.get("qwencleo-asr"), tmp_path)
    fake = FakeQwenAsr()
    e._model, e.loaded = fake, True
    assert e.transcribe(_speech(), SR, language="auto").language == "ar"
    assert fake.calls[0][2] is None


def test_qwencleo_long_audio_is_split(tmp_path: Path) -> None:
    e = QwenAsrPackageEngine(REG.get("qwencleo-asr"), tmp_path)
    fake = FakeQwenAsr()
    e._model, e.loaded = fake, True
    e.transcribe(_speech(150), SR)
    assert len(fake.calls) >= 3 and all(n <= 60 * SR for n, _, _ in fake.calls)


def test_egytalk_rejects_other_languages(tmp_path: Path) -> None:
    e = NemoAsrEngine(REG.get("egytalk-asr"), tmp_path)
    e.loaded = True
    with pytest.raises(InvalidInputError):
        e.transcribe(_speech(), SR, language="en")


def test_egytalk_finds_the_nemo_file(tmp_path: Path) -> None:
    (tmp_path / "asr-egyptian-nemo-v2.0.nemo").write_bytes(b"x")
    e = NemoAsrEngine(REG.get("egytalk-asr"), tmp_path)
    assert e.required_files() == [tmp_path / "asr-egyptian-nemo-v2.0.nemo"]


class FakeNemo:
    def __init__(self, reply: Any) -> None:
        self.reply = reply

    def transcribe(self, audio: list[np.ndarray], batch_size: int, verbose: bool) -> Any:
        assert len(audio) == 1 and batch_size == 1
        return self.reply


@pytest.mark.parametrize(
    "reply",
    [
        ["ازيك عامل ايه"],
        [SimpleNamespace(text="ازيك عامل ايه")],
        ([SimpleNamespace(text="ازيك عامل ايه")], [[]]),  # hybrid models: (best, all)
    ],
)
def test_egytalk_reads_every_nemo_output_shape(tmp_path: Path, reply: Any) -> None:
    e = NemoAsrEngine(REG.get("egytalk-asr"), tmp_path)
    e._model, e.loaded = FakeNemo(reply), True
    assert e.transcribe(_speech(), SR).text == "ازيك عامل ايه"


def test_hypothesis_text_handles_empty() -> None:
    assert hypothesis_text([]) == "" and hypothesis_text("") == ""
