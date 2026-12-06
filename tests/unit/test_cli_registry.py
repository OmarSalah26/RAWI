from __future__ import annotations

from typing import Any

import pytest
from typer.testing import CliRunner

from rawi.cli import app
from rawi.registry.manifest import ModelSpec
from rawi.registry.store import LocalModel, Store

runner = CliRunner()


@pytest.fixture
def fake_pull(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    pulled: list[str] = []

    def pull(self: Store, spec: ModelSpec, progress: Any = None) -> LocalModel:
        target = self.path(spec.name)
        target.mkdir(parents=True, exist_ok=True)
        (target / "weights").write_bytes(b"x" * 2_000_000)
        import json

        (target / "rawi.json").write_text(
            json.dumps(
                {
                    "spec": spec.model_dump(mode="json"),
                    "resolved_revision": "a" * 40,
                    "size_bytes": 2_000_000,
                    "pulled_at": "2026-12-03T00:00:00+00:00",
                }
            )
        )
        pulled.append(spec.name)
        local = self.get(spec.name)
        assert local is not None
        return local

    monkeypatch.setattr(Store, "pull", pull)
    return pulled


def test_pull_list_show_rm(fake_pull: list[str]) -> None:
    r = runner.invoke(app, ["pull", "tiny-voca-ar"])
    assert r.exit_code == 0, r.output
    assert fake_pull == ["tiny-voca-ar"]
    assert "Pulled" in r.output

    r = runner.invoke(app, ["list"])
    assert r.exit_code == 0 and "tiny-voca-ar" in r.output

    r = runner.invoke(app, ["show", "tiny-voca-ar"])
    assert r.exit_code == 0 and "downloaded at" in r.output

    r = runner.invoke(app, ["models", "available"])
    assert r.exit_code == 0 and "✓" in r.output

    r = runner.invoke(app, ["rm", "tiny-voca-ar"], input="n\n")
    assert r.exit_code != 0
    r = runner.invoke(app, ["rm", "tiny-voca-ar", "--yes"])
    assert r.exit_code == 0
    r = runner.invoke(app, ["list"])
    assert "No models downloaded" in r.output


def test_unknown_model_error_has_fix() -> None:
    r = runner.invoke(app, ["pull", "tiny-voca"])
    assert r.exit_code == 1
    assert "Did you mean: tiny-voca-ar," in r.output
    assert "rawi models available" in r.output


def test_rm_not_pulled() -> None:
    r = runner.invoke(app, ["rm", "tiny-voca-ar", "--yes"])
    assert r.exit_code == 1
    assert "rawi pull tiny-voca-ar" in r.output


def test_models_available_lists_all() -> None:
    r = runner.invoke(app, ["models", "available"])
    assert r.exit_code == 0
    for name in (
        "tiny-voca-ar",
        "supertonic-3",
        "tiny-voca-ar-v2",
        "tiny-voca-saudi",
        "tiny-voca-ar-en",
        "whisper-turbo",
        "whisper-small",
        "whisper-large-v3",
        "whisper-medium",
        "cohere-ar",
        "qwen3-asr",
        "sirocco-asr",
        "whisper-dialectal",
    ):
        assert name in r.output


def test_run_stt_dispatches_to_transcribe(
    fake_pull: list[str], tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io

    import numpy as np
    import soundfile as sf

    from rawi.engines.base import TranscriptResult
    from rawi.engines.stt.faster_whisper import FasterWhisperEngine

    monkeypatch.setattr(FasterWhisperEngine, "load", lambda self: None)
    monkeypatch.setattr(
        FasterWhisperEngine,
        "transcribe",
        lambda self, audio, sr, language="ar", **kw: TranscriptResult(
            "مرحبا", language or "?", 1.0
        ),
    )
    wav = tmp_path / "a.wav"
    buf = io.BytesIO()
    sf.write(buf, np.zeros(16000, dtype=np.float32), 16000, format="WAV")
    wav.write_bytes(buf.getvalue())

    r = runner.invoke(app, ["run", "whisper-turbo", str(wav), "-y"])
    assert r.exit_code == 0, r.output
    assert "مرحبا" in r.output
    r = runner.invoke(
        app, ["run", "whisper-turbo", str(wav), "--format", "json", "--language", "auto"]
    )
    assert '"language": "?"' in r.output
    r = runner.invoke(app, ["run", "whisper-turbo", str(tmp_path / "missing.wav")])
    assert r.exit_code == 1 and "not found" in r.output
