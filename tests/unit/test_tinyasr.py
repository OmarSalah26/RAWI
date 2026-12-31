from __future__ import annotations

import gzip
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rawi.engines.factory import engine_class
from rawi.engines.stt import tinyasr
from rawi.engines.stt.tinyasr import TinyAsrEngine, TinyAsrRuntime, join_words
from rawi.errors import InvalidInputError, ModelNotPulledError
from rawi.registry.manifest import Registry

SPEC = Registry.load().get("tinyasr-ar")
SPEECH = np.full(24000, 0.1, dtype=np.float32)
PIECES = [
    [{"text": "مرحبا", "start": 0.2, "end": 0.5}, {"text": "بكم،", "start": 0.5, "end": 0.9}],
    [
        {"text": "ال", "start": 1.0, "end": 1.1},
        {"text": "10", "start": 1.1, "end": 1.4, "join": True},
    ],
]


class FakeRuntime:
    calls: list[dict[str, Any]]
    loaded: tuple[bytes, bytes]
    fail = False

    def __init__(self, wasm: Path) -> None:
        self.calls = []

    def load(self, model: bytes, vad: bytes) -> None:
        self.loaded = (model, vad)

    def transcribe(self, audio: Any, language: str, beam: int = 0, context: str = "") -> Any:
        if self.fail:
            raise RuntimeError("wasm trap")
        self.calls.append({"n": len(audio), "language": language, "beam": beam, "context": context})
        return PIECES


@pytest.fixture
def engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TinyAsrEngine:
    (tmp_path / "models").mkdir()
    (tmp_path / "runtime").mkdir()
    (tmp_path / "models/ar.tzf.gz").write_bytes(gzip.compress(b"model"))
    (tmp_path / "models/silero_vad.onnx.gz").write_bytes(gzip.compress(b"vad"))
    (tmp_path / "runtime/tinyasr-relaxed.wasm").write_bytes(b"\0asm")
    monkeypatch.setattr(tinyasr, "TinyAsrRuntime", FakeRuntime)
    return TinyAsrEngine(SPEC, tmp_path)


def test_manifest_and_factory() -> None:
    assert engine_class("tinyasr") is TinyAsrEngine
    assert SPEC.task == "stt" and SPEC.requires_extra is None and not SPEC.gated
    # The engine's default paths are where the manifest puts the files.
    assert SPEC.assets[0].dest == "runtime"
    assert SPEC.assets[0].url.endswith("/tinyasr-relaxed.wasm")
    assert SPEC.files == ["models/ar.tzf.gz", "models/silero_vad.onnx.gz"]


def test_load_needs_every_file(engine: TinyAsrEngine) -> None:
    (engine.model_dir / "runtime/tinyasr-relaxed.wasm").unlink()
    with pytest.raises(ModelNotPulledError):
        engine.load()


def test_load_unpacks_the_files(engine: TinyAsrEngine) -> None:
    engine.load()
    assert engine._runtime.loaded == (b"model", b"vad")  # type: ignore[union-attr]


def test_transcribe_text_segments_and_resampling(engine: TinyAsrEngine) -> None:
    result = engine.transcribe(SPEECH, 24000, language="ar", prompt="راوي", beam_size=1)
    assert result.text == "مرحبا بكم، ال10"
    assert [(s.start, s.end, s.text) for s in result.segments or []] == [
        (0.2, 0.9, "مرحبا بكم،"),
        (1.0, 1.4, "ال10"),
    ]
    assert result.duration_s == pytest.approx(1.0)
    call = engine._runtime.calls[0]  # type: ignore[union-attr]
    assert call == {"n": 16000, "language": "ar", "beam": 1, "context": "راوي"}


@pytest.mark.parametrize(
    ("given", "code"),
    [(None, "ar"), ("auto", "ar"), ("ar-eg", "ar-EG"), ("ar_MA", "ar-MA"), ("ar-gulf", "ar-Gulf")],
)
def test_language_codes(engine: TinyAsrEngine, given: str | None, code: str) -> None:
    assert engine.transcribe(SPEECH, 24000, language=given).language == code


def test_rejects_other_languages(engine: TinyAsrEngine) -> None:
    with pytest.raises(InvalidInputError) as info:
        engine.transcribe(SPEECH, 24000, language="en")
    assert "ar-EG" in (info.value.fix or "")


def test_silence_is_empty(engine: TinyAsrEngine) -> None:
    result = engine.transcribe(np.zeros(16000, dtype=np.float32), 16000)
    assert result.text == "" and result.segments == []


def test_failure_drops_the_runtime(engine: TinyAsrEngine, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(FakeRuntime, "fail", True)
    with pytest.raises(RuntimeError):
        engine.transcribe(SPEECH, 24000)
    assert not engine.loaded


def test_join_words() -> None:
    assert join_words(PIECES[1]) == "ال10"
    assert join_words([]) == ""


# A module with the few exports the memory helpers use: tinyasr_alloc always returns 1024.
WAT = """
(module
  (import "env" "now" (func (result f64)))
  (memory (export "memory") 1)
  (func (export "tinyasr_alloc") (param i32) (result i32) (i32.const 1024))
  (func (export "tinyasr_dealloc") (param i32 i32))
  (func (export "tinyasr_load") (param i32 i32 i32 i32 i32 i32) (result i32) (i32.const 0)))
"""


@pytest.fixture
def tiny_runtime(tmp_path: Path) -> TinyAsrRuntime:
    import wasmtime

    path = tmp_path / "t.wasm"
    path.write_bytes(wasmtime.wat2wasm(WAT))
    return TinyAsrRuntime(path)


@pytest.mark.parametrize("n", [0, 5, 3000, 6000])
def test_runtime_strings_round_trip(tiny_runtime: TinyAsrRuntime, n: int) -> None:
    text = "ا" * n  # two bytes each: crosses the 4096-byte reads
    assert tiny_runtime.text(tiny_runtime.put(text.encode() + b"\0")) == text


def test_runtime_reports_a_failed_load(tiny_runtime: TinyAsrRuntime) -> None:
    with pytest.raises(RuntimeError, match="tinyasr_load: unknown error"):
        tiny_runtime.load(b"x", b"y")
