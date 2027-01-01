"""Fast tests for masry-speech: a LoRA adapter on voxcpm2 (fake model, no weights)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from rawi.cli import app
from rawi.engines.tts.masry_speech import MasrySpeechEngine
from rawi.registry.manifest import ModelSpec, Registry, builtin_manifest
from rawi.registry.store import METADATA_FILE, Store

SPEC = Registry.load().get("masry-speech")
CLIP = "audio_samples/sample_01.wav"
# Stands in for the repo's text_normalizer.py (gated, so not copied here).
NORMALIZER = """
class EgyptianTextNormalizer:
    @classmethod
    def normalize(cls, text, add_onset_buffer=False):
        return " ".join(text.replace("الـ", "ال ").replace("3", "تلاتة").split())
"""


class FakeVoxCPM:
    skipped: tuple[str, ...] = ()
    last: Any = None

    def __init__(self, **kwargs: Any) -> None:
        self.init = kwargs
        self.calls: list[dict[str, Any]] = []
        self.tts_model = SimpleNamespace(sample_rate=48000)
        FakeVoxCPM.last = self

    def load_lora(self, path: str) -> tuple[list[str], list[str]]:
        self.lora = path
        return ["lora_A", "lora_B"], list(self.skipped)

    def generate(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return np.full(480, 0.1, dtype=np.float32)


@pytest.fixture
def engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MasrySpeechEngine:
    package, model, v2 = (ModuleType(n) for n in ("voxcpm", "voxcpm.model", "voxcpm.model.voxcpm2"))
    package.VoxCPM = FakeVoxCPM  # type: ignore[attr-defined]
    v2.LoRAConfig = lambda **kw: kw  # type: ignore[attr-defined]
    for m in (package, model, v2):
        monkeypatch.setitem(sys.modules, m.__name__, m)
    d = tmp_path / "masry-speech"
    (d / "audio_samples").mkdir(parents=True)
    (d / CLIP).write_bytes(b"wav")
    (d / "text_normalizer.py").write_text(NORMALIZER, encoding="utf-8")
    (d / "lora_config.json").write_text(json.dumps({"lora_config": {"r": 32}}))
    e = MasrySpeechEngine(SPEC, d)
    from rawi.vendor.tiny_voca_ar import numbers

    e._numbers = numbers
    return e


def _loaded(e: MasrySpeechEngine) -> MasrySpeechEngine:
    e._load_model("cpu")
    e.loaded = True
    return e


def test_loads_the_adapter_on_the_shared_base(engine: MasrySpeechEngine) -> None:
    _loaded(engine)
    model = FakeVoxCPM.last
    assert model.init["voxcpm_model_path"] == str(engine.model_dir.parent / "voxcpm2")
    assert model.init["lora_config"] == {"r": 32}
    assert model.lora == str(engine.model_dir)
    assert engine.sample_rate == 48000


def test_refuses_an_adapter_that_does_not_fit(
    engine: MasrySpeechEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(FakeVoxCPM, "skipped", ("lora_C",))
    with pytest.raises(RuntimeError, match="1 skipped"):
        engine._load_model("cpu")


def test_text_is_normalized_in_egyptian_first(engine: MasrySpeechEngine) -> None:
    _loaded(engine).synthesize("عندي 3 كتب\nالـMeeting بكرة")
    texts = [c["text"] for c in FakeVoxCPM.last.calls]
    assert texts == ["، عندي تلاتة كتب.", "، ال Meeting بكرة."]
    assert all(c["cfg_value"] == 1.5 for c in FakeVoxCPM.last.calls)


def test_voices(engine: MasrySpeechEngine) -> None:
    _loaded(engine)
    clip = str(engine.model_dir / CLIP)
    engine.synthesize("صباح الخير")
    engine.synthesize("صباح الخير", voice="auto")
    engine.synthesize("صباح الخير", voice="(An old man)")
    calls = FakeVoxCPM.last.calls
    assert [c["reference_wav_path"] for c in calls] == [clip, None, None]
    assert calls[2]["text"].startswith("(An old man)، ")


def test_manifest() -> None:
    assert SPEC.gated and SPEC.default_voice == "masry"
    assert SPEC.options["ref_audio:masry"] in (SPEC.files or [])
    for spec in builtin_manifest().models:
        if spec.base_model:
            base = Registry.load().get(spec.base_model)
            assert base.requires_extra == spec.requires_extra


def test_pull_fetches_the_base_model_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pulled: list[str] = []

    def download(self: Store, spec: ModelSpec, target: Path, progress: Any) -> str:
        pulled.append(spec.name)
        return spec.revision

    monkeypatch.setattr("rawi.registry.store.extra_installed", lambda extra: True)
    monkeypatch.setattr(Store, "_download_hf", download)
    store = Store(tmp_path)
    assert store.pull(SPEC).name == "masry-speech"
    assert pulled == ["masry-speech", "voxcpm2"]
    assert store.get("voxcpm2") is not None
    assert store.dependents("voxcpm2") == ["masry-speech"]


def test_rm_explains_the_shared_base(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAWI_HOME", str(tmp_path))
    for name in ("masry-speech", "voxcpm2"):
        d = tmp_path / "models" / name
        d.mkdir(parents=True)
        meta = {
            "spec": Registry.load().get(name).model_dump(mode="json"),
            "resolved_revision": "x",
            "size_bytes": 1,
            "pulled_at": "now",
        }
        (d / METADATA_FILE).write_text(json.dumps(meta))
    run = CliRunner()
    declined = run.invoke(app, ["rm", "voxcpm2"], input="n\n")
    assert "masry-speech will stop working" in declined.output
    assert (tmp_path / "models" / "voxcpm2").exists()
    result = run.invoke(app, ["rm", "masry-speech", "-y"])
    assert result.exit_code == 0 and "rawi rm voxcpm2" in result.output
