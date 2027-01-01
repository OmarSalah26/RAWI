from __future__ import annotations

import base64
import io
import json
from collections.abc import Iterator
from typing import Any
from urllib.parse import unquote

import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from rawi.audio import io as aio
from rawi.config import Settings
from rawi.manager import ModelManager
from rawi.server.app import create_app

from .conftest import SR, FakeSTT, FakeTTS, wav_bytes

AR = "مرحبا بكم. هذه تجربة."


@pytest.fixture
def client(settings: Settings, manager: ModelManager) -> Iterator[TestClient]:
    with TestClient(create_app(settings, manager, reap_interval=3600)) as c:
        yield c


def _err(r: Any) -> dict[str, Any]:
    body = r.json()
    assert set(body["error"]) >= {"message", "type", "code"}
    return dict(body["error"])


def test_health(client: TestClient) -> None:
    assert client.get("/").text == "Rawi is running"
    assert client.get("/health").json()["status"] == "ok"


def test_speech_wav(client: TestClient) -> None:
    r = client.post("/v1/audio/speech", json={"model": "tiny-voca-ar", "input": AR})
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "audio/wav"
    assert r.headers["x-rawi-synthetic"] == "true"
    audio, sr = sf.read(io.BytesIO(r.content))
    assert sr == SR and len(audio) > 0


def test_speech_openai_alias_and_voice_warning(client: TestClient) -> None:
    r = client.post("/v1/audio/speech", json={"model": "tts-1", "voice": "alloy", "input": AR})
    assert r.status_code == 200
    assert "alloy" in unquote(r.headers["x-rawi-warnings"])


@pytest.mark.parametrize("fmt", ["flac", "pcm", "mp3"])
def test_speech_formats(client: TestClient, fmt: str) -> None:
    r = client.post(
        "/v1/audio/speech", json={"model": "tiny-voca-ar", "input": AR, "response_format": fmt}
    )
    if fmt == "mp3" and aio.ffmpeg_path() is None:
        assert r.status_code == 400 and "install ffmpeg" in _err(r)["message"]
        return
    assert r.status_code == 200, r.text
    assert len(r.content) > 40


def test_speech_stream_wav(client: TestClient) -> None:
    with client.stream(
        "POST", "/v1/audio/speech", json={"model": "tiny-voca-ar", "input": AR, "stream": True}
    ) as r:
        assert r.status_code == 200
        assert r.headers["x-rawi-synthetic"] == "true"
        data = b"".join(r.iter_bytes())
    assert data[:4] == b"RIFF"
    # header + 3 chunks (two sentences and the trailing empty split) of SR/10 PCM16 samples
    assert len(data) == 44 + 3 * (SR // 10) * 2


def test_speech_stream_error_before_headers(client: TestClient, manager: ModelManager) -> None:
    r = client.post(
        "/v1/audio/speech", json={"model": "tiny-voca-ar", "input": "hello", "stream": True}
    )
    assert r.status_code == 400
    assert "Arabic" in _err(r)["message"]
    assert manager.ps()[0]["in_use"] == 0


def _sse_events(r: Any) -> list[dict[str, Any]]:
    text = "".join(r.iter_text())
    assert text.endswith("\n\n")
    events = []
    for block in text.strip().split("\n\n"):
        assert block.startswith("data: ")
        events.append(json.loads(block[len("data: ") :]))
    return events


def test_speech_not_streamed_by_default(client: TestClient) -> None:
    r = client.post("/v1/audio/speech", json={"model": "tiny-voca-ar", "input": AR})
    assert r.status_code == 200
    assert "x-rawi-processing-ms" in r.headers
    assert "x-rawi-first-chunk-ms" not in r.headers


def test_speech_stream_pcm(client: TestClient) -> None:
    body = {"model": "tiny-voca-ar", "input": AR, "stream": True, "response_format": "pcm"}
    with client.stream("POST", "/v1/audio/speech", json=body) as r:
        assert r.status_code == 200
        assert r.headers["content-type"] == "audio/pcm"
        assert "x-rawi-first-chunk-ms" in r.headers
        data = b"".join(r.iter_bytes())
    assert len(data) == 3 * (SR // 10) * 2


def test_speech_stream_sse(client: TestClient) -> None:
    body = {"model": "tts-1", "input": AR, "stream_format": "sse", "response_format": "pcm"}
    with client.stream("POST", "/v1/audio/speech", json=body) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        assert r.headers["x-rawi-synthetic"] == "true"
        events = _sse_events(r)
    deltas = [e for e in events if e["type"] == "speech.audio.delta"]
    assert len(deltas) == 3
    audio = b"".join(base64.b64decode(e["audio"]) for e in deltas)
    assert len(audio) == 3 * (SR // 10) * 2
    assert events[-1]["type"] == "speech.audio.done"
    assert set(events[-1]["usage"]) == {"input_tokens", "output_tokens", "total_tokens"}


def test_speech_stream_sse_wav_header_in_first_delta(client: TestClient) -> None:
    body = {"model": "tiny-voca-ar", "input": AR, "stream_format": "sse"}
    with client.stream("POST", "/v1/audio/speech", json=body) as r:
        events = _sse_events(r)
    assert base64.b64decode(events[0]["audio"])[:4] == b"RIFF"


def test_speech_stream_audio_format_alone_is_not_streamed(client: TestClient) -> None:
    # OpenAI's default stream_format; without "stream": true the reply is one whole file.
    body = {"model": "tiny-voca-ar", "input": AR, "stream_format": "audio"}
    r = client.post("/v1/audio/speech", json=body)
    assert r.status_code == 200 and "x-rawi-processing-ms" in r.headers


@pytest.mark.skipif(aio.ffmpeg_path() is None, reason="needs ffmpeg")
def test_speech_stream_mp3(client: TestClient) -> None:
    body = {"model": "tiny-voca-ar", "input": AR, "stream": True, "response_format": "mp3"}
    with client.stream("POST", "/v1/audio/speech", json=body) as r:
        assert r.status_code == 200 and r.headers["content-type"] == "audio/mpeg"
        data = b"".join(r.iter_bytes())
    # three separately encoded pieces decode as one stream of all three pieces' audio
    audio, _ = aio.decode(data, SR)
    assert len(audio) >= 3 * (SR // 10)


@pytest.mark.parametrize("fmt", ["flac", "opus"])
def test_speech_stream_rejects_unstreamable_formats(client: TestClient, fmt: str) -> None:
    body = {"model": "tiny-voca-ar", "input": AR, "stream": True, "response_format": fmt}
    r = client.post("/v1/audio/speech", json=body)
    assert r.status_code == 400
    assert "cannot be streamed" in _err(r)["message"]


def test_speech_stream_rejects_unknown_stream_format(client: TestClient) -> None:
    body = {"model": "tiny-voca-ar", "input": AR, "stream_format": "json"}
    r = client.post("/v1/audio/speech", json=body)
    assert r.status_code == 400 and _err(r)["type"] == "invalid_request_error"


def test_speech_sse_error_before_headers(client: TestClient, manager: ModelManager) -> None:
    body = {"model": "tiny-voca-ar", "input": "hello", "stream_format": "sse"}
    r = client.post("/v1/audio/speech", json=body)
    assert r.status_code == 400 and "Arabic" in _err(r)["message"]
    assert manager.ps()[0]["in_use"] == 0


def test_speech_sse_error_mid_stream(
    client: TestClient, manager: ModelManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rawi.errors import InvalidInputError

    original = FakeTTS.synthesize_stream

    def broken(self: FakeTTS, *args: Any, **kwargs: Any) -> Iterator[Any]:
        yield next(original(self, *args, **kwargs))
        raise InvalidInputError("the model broke", fix="rawi ps")

    monkeypatch.setattr(FakeTTS, "synthesize_stream", broken)
    body = {"model": "tiny-voca-ar", "input": AR, "stream_format": "sse"}
    with client.stream("POST", "/v1/audio/speech", json=body) as r:
        assert r.status_code == 200
        events = _sse_events(r)
    assert events[0]["type"] == "speech.audio.delta"
    assert events[-1]["type"] == "error"
    assert "the model broke" in events[-1]["error"]["message"]
    assert manager.ps()[0]["in_use"] == 0


def test_speech_errors(client: TestClient) -> None:
    r = client.post("/v1/audio/speech", json={"model": "nope", "input": AR})
    assert r.status_code == 404 and _err(r)["code"] == "model_not_found"
    r = client.post("/v1/audio/speech", json={"model": "whisper-turbo", "input": AR})
    assert r.status_code == 400 and "/v1/audio/transcriptions" in _err(r)["message"]
    r = client.post("/v1/audio/speech", json={"model": "tiny-voca-ar"})
    assert r.status_code == 400 and _err(r)["type"] == "invalid_request_error"
    r = client.post(
        "/v1/audio/speech", json={"model": "tiny-voca-ar", "input": AR, "response_format": "xx"}
    )
    assert r.status_code == 400


def test_transcription_json_and_alias(client: TestClient) -> None:
    files = {"file": ("a.wav", wav_bytes(), "audio/wav")}
    r = client.post("/v1/audio/transcriptions", data={"model": "whisper-1"}, files=files)
    assert r.status_code == 200, r.text
    assert r.json() == {"text": "مرحبا بكم"}
    assert FakeSTT.last_opts["language"] == "ar"
    assert FakeSTT.last_opts["sample_rate"] == 16000


def test_transcription_verbose_and_text(client: TestClient) -> None:
    files = {"file": ("a.wav", wav_bytes(2.0), "audio/wav")}
    r = client.post(
        "/v1/audio/transcriptions",
        data={"model": "whisper-turbo", "response_format": "verbose_json", "language": "auto"},
        files=files,
    )
    body = r.json()
    assert body["duration"] == pytest.approx(2.0, abs=0.01)
    assert body["segments"][0]["text"] == "مرحبا بكم"
    assert "analysis" not in body  # only models that annotate audio add it
    assert FakeSTT.last_opts["language"] is None
    r = client.post(
        "/v1/audio/transcriptions",
        data={"model": "whisper-turbo", "response_format": "text"},
        files={"file": ("a.wav", wav_bytes(), "audio/wav")},
    )
    assert r.text == "مرحبا بكم"


def test_transcription_errors(client: TestClient, settings: Settings) -> None:
    r = client.post(
        "/v1/audio/transcriptions",
        data={"model": "whisper-1"},
        files={"file": ("a.wav", b"not audio at all", "audio/wav")},
    )
    if aio.ffmpeg_path() is None:  # soundfile can't read it and there is no fallback
        assert r.status_code == 415 and "ffmpeg" in _err(r)["message"]
    else:
        assert r.status_code == 422 and _err(r)["code"] == "bad_audio"
    r = client.post(
        "/v1/audio/transcriptions",
        data={"model": "cohere-ar"},
        files={"file": ("a.wav", wav_bytes(), "audio/wav")},
    )
    assert r.status_code == 404 and "rawi pull cohere-ar" in _err(r)["message"]
    r = client.post(
        "/v1/audio/transcriptions",
        data={"model": "tiny-voca-ar"},
        files={"file": ("a.wav", wav_bytes(), "audio/wav")},
    )
    assert r.status_code == 400
    settings.max_upload_mb = 0
    r = client.post(
        "/v1/audio/transcriptions",
        data={"model": "whisper-1"},
        files={"file": ("a.wav", wav_bytes(), "audio/wav")},
    )
    assert r.status_code == 413


def test_translations_not_supported(client: TestClient) -> None:
    r = client.post("/v1/audio/translations")
    assert r.status_code == 501


def test_models_and_native(client: TestClient, manager: ModelManager) -> None:
    ids = {m["id"] for m in client.get("/v1/models").json()["data"]}
    assert ids == {"tiny-voca-ar", "whisper-turbo", "whisper-small"}
    tags = client.get("/api/tags").json()["models"]
    assert {t["name"] for t in tags} == ids
    show = client.post("/api/show", json={"name": "tiny-voca-ar"}).json()
    assert show["loaded"] is False
    client.post("/v1/audio/speech", json={"model": "tiny-voca-ar", "input": AR})
    ps = client.get("/api/ps").json()["models"]
    assert [m["name"] for m in ps] == ["tiny-voca-ar"]
    r = client.request("DELETE", "/api/delete", json={"name": "tiny-voca-ar"})
    assert r.status_code == 200
    assert not manager.is_loaded("tiny-voca-ar")
    assert FakeTTS.unloads == 1
    r = client.request("DELETE", "/api/delete", json={"name": "tiny-voca-ar"})
    assert r.status_code == 404


def test_pull_streams_ndjson(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    from rawi.registry.store import Store

    def fake_pull(self: Store, spec: Any, progress: Any = None) -> Any:
        if progress:
            progress("downloading", 50, 100)
            progress("downloading", 100, 100)
        return self.require(spec.name)

    monkeypatch.setattr(Store, "pull", fake_pull)
    with client.stream("POST", "/api/pull", json={"name": "whisper-turbo"}) as r:
        lines = [json.loads(x) for x in r.iter_lines() if x]
    assert lines[-1]["status"] == "success"
    assert any(line.get("completed") == 50 for line in lines)
    r = client.post("/api/pull", json={"name": "whisper-turbo", "stream": False})
    assert r.json()["status"] == "success"


def test_api_key_auth(settings: Settings, manager: ModelManager) -> None:
    settings.api_key = "s3cret"
    with TestClient(create_app(settings, manager, reap_interval=3600)) as c:
        assert c.get("/health").status_code == 200
        r = c.get("/v1/models")
        assert r.status_code == 401 and _err(r)["code"] == "invalid_api_key"
        assert c.get("/v1/models", headers={"Authorization": "Bearer nope"}).status_code == 401
        ok = c.get("/v1/models", headers={"Authorization": "Bearer s3cret"})
        assert ok.status_code == 200


def test_health_probes_log_at_debug(client: TestClient, caplog: pytest.LogCaptureFixture) -> None:
    import logging

    with caplog.at_level(logging.DEBUG, logger="rawi.server"):
        client.get("/health")
        client.get("/v1/models")
    levels = {
        r.getMessage().split()[1]: r.levelno for r in caplog.records if "->" in r.getMessage()
    }
    assert levels == {"/health": logging.DEBUG, "/v1/models": logging.INFO}
