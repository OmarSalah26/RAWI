"""tiny-voca-ar-en (code-switching) engine, with a fake ONNX session (no model download)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rawi.engines.factory import create_engine
from rawi.engines.tts.tiny_voca_cs import TinyVocaCodeSwitchEngine
from rawi.errors import InvalidInputError, ModelNotPulledError
from rawi.registry.manifest import Registry


class FakeSession:
    def __init__(self) -> None:
        self.voices: list[int] = []

    def run(self, _outputs: Any, feeds: dict[str, Any]) -> tuple[Any, Any]:
        self.voices.append(int(feeds["voice"][0]))
        return np.zeros((1, 2400), dtype=np.float32), None


def _model_dir(d: Path, phonemizer: bool = True) -> Path:
    (d / "onnx").mkdir()
    (d / "onnx" / "model.onnx").write_bytes(b"")
    (d / "onnx" / "model.json").write_text(json.dumps({"sample_rate": 24000, "max_tokens": 512}))
    (d / "catt" / "ed_model").mkdir(parents=True)
    for f in ("encoder.onnx", "decoder.onnx"):
        (d / "catt" / "ed_model" / f).write_bytes(b"")
    if phonemizer:
        (d / "phonemizer").mkdir()
    return d


@pytest.fixture
def session(monkeypatch: pytest.MonkeyPatch) -> FakeSession:
    import onnxruntime

    s = FakeSession()
    monkeypatch.setattr(onnxruntime, "InferenceSession", lambda *a, **k: s)
    return s


@pytest.fixture
def fake_dizione(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip loading the real 3 MB lexicon: unit tests only check the wiring."""
    from rawi.vendor.dizione import engine

    monkeypatch.setattr(engine, "Phonemizer", lambda directory: ("phonemizer", directory))


def test_spec_and_factory(tmp_path: Path) -> None:
    spec = Registry.load().get("tiny-voca-ar-en")
    assert spec.languages == ["ar", "en"]
    assert [v.name for v in spec.voices] == ["arcs_male", "arcs_female"]
    assert isinstance(create_engine(spec, tmp_path), TinyVocaCodeSwitchEngine)


def test_missing_phonemizer_files(tmp_path: Path, session: FakeSession) -> None:
    spec = Registry.load().get("tiny-voca-ar-en")
    with pytest.raises(ModelNotPulledError):
        TinyVocaCodeSwitchEngine(spec, _model_dir(tmp_path, phonemizer=False)).load()


def test_load_points_dizione_at_pulled_files(
    tmp_path: Path, session: FakeSession, fake_dizione: None
) -> None:
    from rawi.vendor import dizione

    spec = Registry.load().get("tiny-voca-ar-en")
    (_model_dir(tmp_path) / "phonemizer" / "lexicon.tsv").write_text("a\tb\n")
    e = TinyVocaCodeSwitchEngine(spec, tmp_path)
    e.load()
    assert dizione._default == ("phonemizer", tmp_path / "phonemizer")
    e.unload()
    assert dizione._default is None


def test_sentences_keep_english_and_article(tmp_path: Path) -> None:
    spec = Registry.load().get("tiny-voca-ar-en")
    e = TinyVocaCodeSwitchEngine(spec, tmp_path)
    e.loaded = True  # _prepare only splits text; no model needed
    sentences, voice = e._prepare(
        "اجتماع الـ team على Zoom. افتح Node.js الآن", "arcs_female", 1.0, []
    )
    assert sentences == ["اجتماع الـ team على Zoom.", "افتح Node.js الآن."]
    assert voice == 1
    with pytest.raises(InvalidInputError):
        e._prepare("!!! ...", None, 1.0, [])
