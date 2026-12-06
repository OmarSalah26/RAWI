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
    assert "rawi models" in r.output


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


@pytest.fixture
def fake_extras(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, list[str]]]:
    """Pretend the qwen extra is missing; record installs instead of running uv."""
    from rawi import extras

    installed: list[tuple[str, list[str]]] = []
    missing = {"qwen": ["torch>=2.4", "transformers>=5.13.0"]}
    monkeypatch.setattr(extras, "missing_requirements", lambda extra: missing.get(extra, []))
    monkeypatch.setattr(
        extras, "install_command", lambda extra, reqs: ["uv", "pip", "install", *reqs]
    )

    def install(extra: str, reqs: list[str]) -> None:
        installed.append((extra, reqs))
        missing.pop(extra, None)

    monkeypatch.setattr(extras, "install", install)
    return installed


def test_pull_offers_to_install_missing_extra(
    fake_pull: list[str], fake_extras: list[tuple[str, list[str]]]
) -> None:
    r = runner.invoke(app, ["pull", "qwen3-asr"], input="y\n")
    assert r.exit_code == 0, r.output
    assert "needs the optional 'qwen' dependencies" in r.output
    assert "uv pip install" in r.output
    assert fake_extras == [("qwen", ["torch>=2.4", "transformers>=5.13.0"])]
    assert fake_pull == ["qwen3-asr"]


def test_pull_declining_install_shows_manual_fix(
    fake_pull: list[str], fake_extras: list[tuple[str, list[str]]]
) -> None:
    r = runner.invoke(app, ["pull", "qwen3-asr"], input="n\n")
    assert r.exit_code == 1
    assert 'pip install "rawi-speech[qwen]"' in r.output
    assert fake_extras == [] and fake_pull == []


def test_pull_yes_installs_without_asking(
    fake_pull: list[str], fake_extras: list[tuple[str, list[str]]]
) -> None:
    r = runner.invoke(app, ["pull", "qwen3-asr", "--yes"])
    assert r.exit_code == 0, r.output
    assert "Install them now?" not in r.output
    assert fake_extras and fake_pull == ["qwen3-asr"]


def test_pull_model_without_extra_skips_the_check(
    fake_pull: list[str], fake_extras: list[tuple[str, list[str]]]
) -> None:
    r = runner.invoke(app, ["pull", "tiny-voca-ar"])
    assert r.exit_code == 0, r.output
    assert "optional" not in r.output and fake_extras == []


def test_bare_models_lists_the_library() -> None:
    r = runner.invoke(app, ["models"])
    assert r.exit_code == 0, r.output
    assert "tiny-voca-ar" in r.output and "whisper-turbo" in r.output
    assert "rawi pull <name>" in r.output and "rawi list" in r.output


def test_models_task_filter() -> None:
    r = runner.invoke(app, ["models", "--task", "stt"])
    assert r.exit_code == 0, r.output
    assert "whisper-turbo" in r.output and "tiny-voca-ar " not in r.output
    r = runner.invoke(app, ["models", "available", "-t", "tts"])
    assert r.exit_code == 0 and "tiny-voca-ar" in r.output and "whisper-turbo" not in r.output


def test_unknown_task_has_fix() -> None:
    r = runner.invoke(app, ["models", "--task", "music"])
    assert r.exit_code == 1
    assert "--task tts or --task stt" in r.output


def test_list_task_filter_and_hints(fake_pull: list[str]) -> None:
    runner.invoke(app, ["pull", "tiny-voca-ar"])
    r = runner.invoke(app, ["list", "--task", "tts"])
    assert "tiny-voca-ar" in r.output and "rawi models" in r.output
    r = runner.invoke(app, ["list", "--task", "stt"])
    assert "No STT models downloaded yet." in r.output and "rawi models" in r.output
