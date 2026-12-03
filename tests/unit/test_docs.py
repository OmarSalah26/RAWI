"""Keep code in the docs true to the code base."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from rawi.engines.base import STTEngine, TranscriptResult
from rawi.errors import ModelNotPulledError
from rawi.registry.manifest import Manifest, ModelSpec

DOCS = Path(__file__).resolve().parents[2] / "docs"


def _blocks(name: str, lang: str) -> list[str]:
    text = (DOCS / name).read_text(encoding="utf-8")
    return re.findall(rf"```{lang}\n(.*?)```", text, flags=re.S)


def test_models_md_manifest_example_validates() -> None:
    (example,) = [b for b in _blocks("MODELS.md", "yaml") if "models:" in b]
    manifest = Manifest.model_validate(yaml.safe_load(example))
    assert manifest.models[0].engine == "faster_whisper"


def test_models_md_engine_example_runs(tmp_path: Path) -> None:
    (code,) = [b for b in _blocks("MODELS.md", "python") if "docs-example: engine" in b]
    ns: dict[str, Any] = {"__name__": "docs_example"}
    exec(compile(code, "MODELS.md", "exec"), ns)
    cls = ns["MyEngine"]
    assert issubclass(cls, STTEngine)
    spec = ModelSpec(name="my-model", task="stt", engine="my_engine", repo="me/my-model")
    engine = cls(spec, tmp_path)
    with pytest.raises(ModelNotPulledError):
        engine.load()
    (tmp_path / "model.bin").write_bytes(b"x")
    result = engine.transcribe(np.zeros(8000, dtype=np.float32), 8000)
    assert isinstance(result, TranscriptResult) and result.duration_s == pytest.approx(1.0)
    engine.unload()
    assert not engine.loaded
