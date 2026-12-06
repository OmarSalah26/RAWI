from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rawi.engines.factory import engine_class
from rawi.engines.stt import sirocco
from rawi.engines.stt.sirocco import SiroccoAsrEngine
from rawi.errors import InvalidInputError, MissingExtraError
from rawi.registry.manifest import Registry

SPEC = Registry.load().get("sirocco-asr")
SR = 16000


def _speech(seconds: float = 1.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (0.3 * rng.standard_normal(int(seconds * SR))).astype(np.float32)


def test_factory_and_manifest() -> None:
    assert engine_class("sirocco_asr") is SiroccoAsrEngine
    assert SPEC.task == "stt" and SPEC.requires_extra == "sirocco" and not SPEC.gated
    assert SPEC.license == "CC-BY-NC-4.0"
    assert "Non-commercial" in (SPEC.description_en or "")
    assert SPEC.languages == ["ar"]
    # the remote decoder must be downloaded with the weights; the repo's server code must not
    assert "modeling_hybrid.py" in (SPEC.files or [])
    assert "server.py" not in (SPEC.files or [])


def test_missing_extra(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sirocco, "extra_installed", lambda extra: False)
    with pytest.raises(MissingExtraError) as info:
        SiroccoAsrEngine(SPEC, tmp_path).load()
    assert info.value.fix == 'pip install "rawi-speech[sirocco]"'


def test_old_transformers_counts_as_missing_extra(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sirocco, "extra_installed", lambda extra: True)
    monkeypatch.setattr(sirocco, "transformers_supports_sirocco", lambda: False)
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(MissingExtraError):
        SiroccoAsrEngine(SPEC, tmp_path).load()


class FakeModel:
    def __init__(self, reply: str = "مرحبا بكم") -> None:
        self.reply = reply
        self.calls: list[tuple[int, dict[str, Any]]] = []

    def transcribe(self, audio: np.ndarray, **kwargs: Any) -> str:
        self.calls.append((len(audio), kwargs))
        return f" {self.reply} "


def _engine(tmp_path: Path, **opts: Any) -> tuple[SiroccoAsrEngine, FakeModel]:
    e = SiroccoAsrEngine(SPEC, tmp_path, **opts)
    fake = FakeModel()
    e._model = fake
    e.loaded = True
    return e, fake


def test_transcribe_calls_model(tmp_path: Path) -> None:
    e, fake = _engine(tmp_path)
    r = e.transcribe(_speech(2), SR)
    assert r.text == "مرحبا بكم" and r.language == "ar"
    assert fake.calls[0][1] == {"batch_size": 1}


def test_auto_means_arabic(tmp_path: Path) -> None:
    e, _ = _engine(tmp_path)
    assert e.transcribe(_speech(), SR, language="auto").language == "ar"


def test_digits_and_latin_options(tmp_path: Path) -> None:
    e, fake = _engine(tmp_path, digits="true")
    e.transcribe(_speech(), SR, latin=True)
    assert fake.calls[0][1] == {"batch_size": 1, "digits": True, "latin": True}


def test_silence_and_language_check(tmp_path: Path) -> None:
    e, fake = _engine(tmp_path)
    r = e.transcribe(np.zeros(SR, dtype=np.float32), SR)
    assert r.text == "" and fake.calls == []
    with pytest.raises(InvalidInputError, match="Arabic only"):
        e.transcribe(_speech(), SR, language="en")


def test_resamples_to_16k(tmp_path: Path) -> None:
    e, fake = _engine(tmp_path)
    e.transcribe(_speech(2), 8000)  # 4 s of 8 kHz noise becomes 4 s at 16 kHz
    assert abs(fake.calls[0][0] - 4 * SR) < SR // 2
