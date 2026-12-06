from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pytest

from rawi.engines.factory import engine_class
from rawi.engines.stt import qwen3
from rawi.engines.stt.qwen3 import Qwen3AsrEngine, split_points
from rawi.errors import InvalidInputError, MissingExtraError
from rawi.registry.manifest import Registry

SPEC = Registry.load().get("qwen3-asr")
SR = 16000


def _speech(seconds: float = 1.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (0.3 * rng.standard_normal(int(seconds * SR))).astype(np.float32)


def test_factory_and_manifest() -> None:
    assert engine_class("qwen3_asr") is Qwen3AsrEngine
    assert SPEC.task == "stt" and SPEC.requires_extra == "qwen" and not SPEC.gated
    assert SPEC.license == "Apache-2.0"
    assert "ar" in SPEC.languages


def test_missing_extra(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(qwen3, "extra_installed", lambda extra: False)
    with pytest.raises(MissingExtraError) as info:
        Qwen3AsrEngine(SPEC, tmp_path).load()
    assert info.value.fix == 'pip install "rawi-speech[qwen]"'


def test_old_transformers_counts_as_missing_extra(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(qwen3, "extra_installed", lambda extra: True)
    monkeypatch.setattr(qwen3, "transformers_supports_qwen3", lambda: False)
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(MissingExtraError):
        Qwen3AsrEngine(SPEC, tmp_path).load()


def test_split_points_short_audio() -> None:
    assert split_points(np.zeros(30 * SR, dtype=np.float32), SR) == []


def test_split_points_cut_at_quietest_frame() -> None:
    audio = _speech(150)
    quiet = 50 * SR
    audio[quiet : quiet + SR // 2] = 0.0  # a pause 50 s in
    cuts = split_points(audio, SR)
    assert quiet <= cuts[0] <= quiet + SR // 2
    bounds = [0, *cuts, len(audio)]
    assert all(b - a <= 60 * SR for a, b in itertools.pairwise(bounds))


class Recorder:
    def __init__(self, reply: tuple[str, str | None]) -> None:
        self.reply = reply
        self.calls: list[tuple[int, str | None, int]] = []

    def __call__(
        self, audio: np.ndarray, language: str | None, max_new_tokens: int
    ) -> tuple[str, str | None]:
        self.calls.append((len(audio), language, max_new_tokens))
        return self.reply


def _engine(tmp_path: Path, reply: tuple[str, str | None]) -> tuple[Qwen3AsrEngine, Recorder]:
    e = Qwen3AsrEngine(SPEC, tmp_path)
    rec = Recorder(reply)
    e._generate = rec  # type: ignore[method-assign]
    e.loaded = True
    return e, rec


def test_forced_language(tmp_path: Path) -> None:
    e, rec = _engine(tmp_path, ("مرحبا بكم", None))
    r = e.transcribe(_speech(2), SR)
    assert r.text == "مرحبا بكم" and r.language == "ar"
    assert rec.calls[0][1] == "ar" and rec.calls[0][2] == 64


def test_auto_language_maps_name_to_code(tmp_path: Path) -> None:
    e, rec = _engine(tmp_path, ("hello", "English"))
    r = e.transcribe(_speech(2), SR, language="auto")
    assert rec.calls[0][1] is None
    assert r.language == "en"


def test_long_audio_is_split_and_joined(tmp_path: Path) -> None:
    e, rec = _engine(tmp_path, ("جزء", None))
    r = e.transcribe(_speech(130), SR)
    assert len(rec.calls) == 3
    assert r.text == "جزء جزء جزء"
    assert all(n <= 60 * SR for n, _, _ in rec.calls)


def test_silence_and_language_check(tmp_path: Path) -> None:
    e, rec = _engine(tmp_path, ("should not run", None))
    r = e.transcribe(np.zeros(SR, dtype=np.float32), SR)
    assert r.text == "" and rec.calls == []
    with pytest.raises(InvalidInputError, match="does not support language 'xx'"):
        e.transcribe(_speech(), SR, language="xx")


def test_resamples_to_16k(tmp_path: Path) -> None:
    e, rec = _engine(tmp_path, ("x", None))
    e.transcribe(_speech(2), 8000)  # 4 s of 8 kHz noise becomes 4 s at 16 kHz
    assert abs(rec.calls[0][0] - 4 * SR) < SR // 2
