from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rawi.engines.factory import create_engine, engine_class
from rawi.engines.tts.tiny_voca import TinyVocaEngine
from rawi.errors import EngineUnavailableError, InvalidInputError, ModelNotPulledError
from rawi.registry.manifest import Registry

SPEC = Registry.load().get("tiny-voca-ar")


def test_factory_resolves_tiny_voca_lazily() -> None:
    assert engine_class("tiny_voca_onnx") is TinyVocaEngine


def test_factory_unknown_engine() -> None:
    with pytest.raises(EngineUnavailableError, match="no engine named"):
        engine_class("nope")


def test_factory_imports_no_torch() -> None:
    import subprocess
    import sys

    code = (
        "import sys\n"
        "from rawi.engines.factory import engine_class\n"
        "names = ('tiny_voca_onnx', 'supertonic_onnx', 'faster_whisper', 'cohere_asr',"
        " 'qwen3_asr', 'sirocco_asr')\n"
        "[engine_class(n) for n in names]\n"
        "print([m for m in ('torch', 'transformers', 'faster_whisper', 'onnxruntime')"
        " if m in sys.modules])\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_vendored_frontend_matches_model() -> None:
    from rawi.vendor.tiny_voca_ar import text

    # Value of "frontend_fingerprint" in oddadmix/tiny-voca-arabic onnx/model.json @ a0123ed.
    assert text.frontend_fingerprint() == (
        "8b5781d0348623398ce7ce16b5013e1ccea1ee8dd2d6e9f9f3db0398ab0d32c2"
    )
    assert len(text.SYMBOLS) == 49


def test_vendored_numbers() -> None:
    from rawi.vendor.tiny_voca_ar.numbers import expand_numbers

    assert expand_numbers("35%") == "خمسة وثلاثون في المائة"


def test_missing_files_mean_not_pulled(tmp_path: Path) -> None:
    engine = create_engine(SPEC, tmp_path)
    with pytest.raises(ModelNotPulledError):
        engine.load()


class FakeSession:
    def __init__(self) -> None:
        self.calls: list[int] = []

    def run(self, _outputs: Any, feeds: dict[str, Any]) -> tuple[Any, Any]:
        n = feeds["tokens"].shape[1]
        self.calls.append(n)
        assert feeds["tokens"].dtype == np.int64 and feeds["speed"].dtype == np.float32
        return np.full((1, n * 100), 0.5, dtype=np.float32), None


class FakeFront:
    class NothingToPronounce(ValueError):
        pass

    def phonemize(self, piece: str) -> Any:
        letters = [c for c in piece if "ء" <= c <= "ي"]
        if not letters:
            raise self.NothingToPronounce
        return _Ph(len(letters))


class _Ph:
    def __init__(self, n: int) -> None:
        self.ids = tuple([1] * n)
        self.stress = tuple([0] * n)

    def __len__(self) -> int:
        return len(self.ids)


@pytest.fixture
def engine(tmp_path: Path) -> TinyVocaEngine:
    from rawi.vendor.tiny_voca_ar import numbers

    e = TinyVocaEngine(SPEC, tmp_path)
    e._session = FakeSession()
    e._front = FakeFront()
    e._numbers = numbers
    e.budget = 60
    e.loaded = True
    return e


def test_synthesize_joins_sentences_with_silence(engine: TinyVocaEngine) -> None:
    result = engine.synthesize("مرحبا بكم. كيف الحال")
    assert result.sample_rate == 24000
    assert result.audio.dtype == np.float32
    gap = int(0.12 * 24000)
    assert len(result.audio) == (8 + 8) * 100 + gap  # letters x 100 samples + one gap
    assert result.warnings == []


def test_long_text_is_chunked_under_budget(engine: TinyVocaEngine) -> None:
    para = "، ".join(["هذه جملة طويلة نسبيا"] * 30) + "."
    result = engine.synthesize(para)
    session = engine._session
    assert isinstance(session, FakeSession)
    assert len(session.calls) > 1
    assert max(session.calls) <= engine.budget
    assert result.duration_s > 0


def test_stream_yields_per_sentence(engine: TinyVocaEngine) -> None:
    chunks = list(engine.synthesize_stream("واحد. اثنان. ثلاثة"))
    assert len(chunks) == 3


def test_stream_cuts_long_sentences_at_commas(engine: TinyVocaEngine) -> None:
    long = "ذهبنا إلى السوق في الصباح الباكر، واشترينا خبزا وجبنا، ثم عدنا إلى البيت."
    engine.budget = 10_000
    session = engine._session
    assert isinstance(session, FakeSession)
    chunks = list(engine.synthesize_stream(long))
    assert len(chunks) == 3 and len(session.calls) == 3  # one model call per clause
    session.calls.clear()
    engine.synthesize(long)
    assert len(session.calls) == 1  # non-streaming keeps the whole sentence


def test_warnings_and_voice_fallback(engine: TinyVocaEngine) -> None:
    result = engine.synthesize("مرحبا hello", voice="alloy")
    assert any("alloy" in w for w in result.warnings)
    assert any("hello" in w for w in result.warnings)


def test_input_validation(engine: TinyVocaEngine) -> None:
    with pytest.raises(InvalidInputError):
        engine.synthesize("   ")
    with pytest.raises(InvalidInputError, match="no Arabic"):
        engine.synthesize("hello world")
    with pytest.raises(InvalidInputError, match="speed"):
        engine.synthesize("مرحبا", speed=10)


def test_peak_is_limited(engine: TinyVocaEngine) -> None:
    class Loud(FakeSession):
        def run(self, _o: Any, feeds: dict[str, Any]) -> tuple[Any, Any]:
            return np.full((1, 1000), 3.0, dtype=np.float32), None

    engine._session = Loud()
    assert float(np.abs(engine.synthesize("مرحبا").audio).max()) <= 0.99 + 1e-6


def test_load_reads_budget_from_model_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import onnxruntime

    (tmp_path / "onnx").mkdir()
    (tmp_path / "onnx" / "model.onnx").write_bytes(b"")
    (tmp_path / "onnx" / "model.json").write_text(
        json.dumps({"sample_rate": 24000, "max_tokens": 512})
    )
    (tmp_path / "catt" / "ed_model").mkdir(parents=True)
    for f in ("encoder.onnx", "decoder.onnx"):
        (tmp_path / "catt" / "ed_model" / f).write_bytes(b"")
    monkeypatch.setattr(onnxruntime, "InferenceSession", lambda *a, **k: FakeSession())
    e = TinyVocaEngine(SPEC, tmp_path, threads=2)
    e.load()
    assert e.budget == 500
    assert e.loaded
    e.unload()
    assert not e.loaded


class _OptionalFront(FakeFront):
    """Marks every other phoneme as an optional case ending, like the real front end."""

    def phonemize(self, piece: str) -> Any:
        from rawi.vendor.tiny_voca_ar.text import Phonemized

        n = len([c for c in piece if "ء" <= c <= "ي"])
        if not n:
            raise self.NothingToPronounce
        return Phonemized(("a",) * n, (41,) * n, (0,) * n, (), tuple(i % 2 for i in range(n)), ())

    @staticmethod
    def drop(ph: Any, remove: list[int]) -> Any:
        from rawi.vendor.tiny_voca_ar.text import drop

        return drop(ph, remove)


@pytest.mark.parametrize(
    ("name", "kwargs", "expected"),
    [
        ("tiny-voca-ar", {}, 7),  # MSA: case endings kept
        ("tiny-voca-saudi", {}, 4),  # manifest option case_endings: false
        ("tiny-voca-saudi", {"case_endings": True}, 7),  # per-call override
        ("tiny-voca-ar", {"case_endings": "false"}, 4),
    ],
)
def test_case_endings_option(
    tmp_path: Path, name: str, kwargs: dict[str, Any], expected: int
) -> None:
    from rawi.vendor.tiny_voca_ar import numbers

    e = TinyVocaEngine(Registry.load().get(name), tmp_path)
    e._session = FakeSession()
    e._front = _OptionalFront()
    e._numbers = numbers
    e.loaded = True
    e.synthesize("مرحباكم", **kwargs)  # 7 letters
    assert e._session.calls == [expected]


def test_v2_voices_map_to_ids(tmp_path: Path) -> None:
    spec = Registry.load().get("tiny-voca-ar-v2")
    e = TinyVocaEngine(spec, tmp_path)
    assert [v.name for v in spec.voices][:2] == ["a000", "am6"]
    assert e.resolve_voice("pm2", []) == 7
    assert e.resolve_voice("3", []) == 3
