"""The official OpenAI Python SDK works against Rawi unchanged (base_url swap only)."""

from __future__ import annotations

import base64
import json
import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
import uvicorn

from rawi.config import Settings
from rawi.manager import ModelManager
from rawi.server.app import create_app

from .conftest import wav_bytes

openai = pytest.importorskip("openai")

AR = "مرحبا بكم في راوي."


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture
def base_url(settings: Settings, manager: ModelManager) -> Iterator[str]:
    port = _free_port()
    config = uvicorn.Config(
        create_app(settings, manager, reap_interval=3600),
        host="127.0.0.1",
        port=port,
        log_level="warning",
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline, "server did not start"
        time.sleep(0.02)
    yield f"http://127.0.0.1:{port}/v1"
    server.should_exit = True
    thread.join(5)


@pytest.fixture
def client(base_url: str) -> object:
    return openai.OpenAI(base_url=base_url, api_key="unused")


def test_speech_create(client: object, tmp_path: Path) -> None:
    resp = client.audio.speech.create(  # type: ignore[attr-defined]
        model="tiny-voca-ar", voice="alloy", input=AR
    )
    out = tmp_path / "out.wav"
    resp.write_to_file(out)
    assert out.read_bytes()[:4] == b"RIFF"


def test_speech_streaming_response(client: object) -> None:
    with client.audio.speech.with_streaming_response.create(  # type: ignore[attr-defined]
        model="tts-1", voice="alloy", input=AR, response_format="pcm"
    ) as resp:
        data = b"".join(resp.iter_bytes())
    assert len(data) > 0 and len(data) % 2 == 0


def test_speech_sse_with_openai_sdk(client: object) -> None:
    with client.audio.speech.with_streaming_response.create(  # type: ignore[attr-defined]
        model="tts-1", voice="alloy", input=AR, response_format="pcm", stream_format="sse"
    ) as resp:
        lines = [line for line in resp.iter_lines() if line]
    events = [json.loads(line.removeprefix("data: ")) for line in lines]
    assert events[0]["type"] == "speech.audio.delta"
    assert len(base64.b64decode(events[0]["audio"])) > 0
    assert events[-1]["type"] == "speech.audio.done"


def test_transcriptions_create(client: object, tmp_path: Path) -> None:
    audio = tmp_path / "a.wav"
    audio.write_bytes(wav_bytes())
    with audio.open("rb") as f:
        t = client.audio.transcriptions.create(model="whisper-1", file=f)  # type: ignore[attr-defined]
    assert t.text == "مرحبا بكم"
    with audio.open("rb") as f:
        v = client.audio.transcriptions.create(  # type: ignore[attr-defined]
            model="whisper-turbo", file=f, response_format="verbose_json", language="ar"
        )
    assert v.language == "ar" and v.duration > 0


def test_models_list(client: object) -> None:
    ids = {m.id for m in client.models.list()}  # type: ignore[attr-defined]
    assert "tiny-voca-ar" in ids


def test_errors_surface_as_openai_errors(client: object) -> None:
    with pytest.raises(openai.NotFoundError) as exc:
        client.audio.speech.create(model="nope", voice="alloy", input=AR)  # type: ignore[attr-defined]
    assert "nope" in str(exc.value)
