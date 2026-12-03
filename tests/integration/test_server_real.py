"""Real models behind the real server, driven by the OpenAI SDK. Run with: uv run pytest -m slow"""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
import uvicorn

from rawi.config import Settings
from rawi.registry.manifest import Registry
from rawi.registry.store import Store
from rawi.server.app import create_app
from rawi.text.metrics import cer

pytestmark = pytest.mark.slow
openai = pytest.importorskip("openai")

SENTENCE = "مرحبا بكم في راوي، منصة الكلام العربي"


@pytest.fixture(scope="module")
def base_url(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    home = tmp_path_factory.mktemp("home")
    settings = Settings(home=home, api_key=None)
    store = Store(settings.models_dir)
    registry = Registry.load()
    for name in ("tiny-voca-ar", "whisper-turbo"):
        store.pull(registry.get(name))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(create_app(settings), host="127.0.0.1", port=port, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}/v1"
    server.should_exit = True
    thread.join(10)


def test_openai_sdk_round_trip(base_url: str, tmp_path: Path) -> None:
    client = openai.OpenAI(base_url=base_url, api_key="unused")
    speech = tmp_path / "speech.wav"
    client.audio.speech.create(model="tiny-voca-ar", voice="alloy", input=SENTENCE).write_to_file(
        speech
    )
    with speech.open("rb") as f:
        text = client.audio.transcriptions.create(model="whisper-1", file=f, language="ar").text
    score = cer(SENTENCE, text)
    print(f"server round trip: {text!r} CER={score:.3f}")
    assert score < 0.15

    started = time.perf_counter()
    with speech.open("rb") as f:  # warm: the model is already loaded
        client.audio.transcriptions.create(model="whisper-1", file=f)
    warm = time.perf_counter() - started
    print(f"warm transcription: {warm:.2f}s")
    assert warm < 30
