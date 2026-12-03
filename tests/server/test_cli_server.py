"""`rawi run` and `rawi ps` talk to a running server."""

from __future__ import annotations

import re
import wave
from pathlib import Path

import pytest
from typer.testing import CliRunner

from rawi.cli import app

from .conftest import wav_bytes
from .test_openai_compat import base_url  # noqa: F401  (fixture)

runner = CliRunner()


@pytest.fixture
def env(base_url: str, settings: object, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    port = base_url.rsplit(":", 1)[1].split("/")[0]
    monkeypatch.setenv("RAWI_HOME", str(settings.home))  # type: ignore[attr-defined]
    monkeypatch.setenv("RAWI_HOST", "127.0.0.1")
    monkeypatch.setenv("RAWI_PORT", port)
    monkeypatch.delenv("RAWI_API_KEY", raising=False)


def test_run_tts_uses_server(env: None, tmp_path: Path) -> None:
    out = tmp_path / "s.wav"
    r = runner.invoke(app, ["run", "tiny-voca-ar", "مرحبا بكم.", "-o", str(out)])
    assert r.exit_code == 0, r.output
    with wave.open(str(out)) as w:
        assert w.getnframes() > 0
    r = runner.invoke(app, ["ps"])
    assert r.exit_code == 0 and "tiny-voca-ar" in r.stdout


def test_run_stt_uses_server(env: None, tmp_path: Path) -> None:
    audio = tmp_path / "a.wav"
    audio.write_bytes(wav_bytes())
    r = runner.invoke(app, ["run", "whisper-turbo", str(audio)])
    assert r.exit_code == 0, r.output
    assert r.stdout.strip().splitlines()[-1] == "مرحبا بكم"


def test_ps_without_server(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    monkeypatch.setenv("RAWI_HOME", str(tmp_path))
    monkeypatch.setenv("RAWI_PORT", str(port))
    r = runner.invoke(app, ["ps"])
    assert r.exit_code == 1 and "rawi serve" in r.output


def test_serve_help() -> None:
    r = runner.invoke(app, ["serve", "--help"], env={"NO_COLOR": "1", "TERM": "dumb"})
    plain = re.sub(r"\x1b\[[0-9;]*m", "", r.output)
    assert r.exit_code == 0 and "--keep-alive" in plain
