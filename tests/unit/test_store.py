from __future__ import annotations

import hashlib
import io
import json
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import httpx
import huggingface_hub
import pytest
from huggingface_hub.errors import GatedRepoError

from rawi.errors import DownloadError, GatedModelError, MissingExtraError, ModelNotPulledError
from rawi.registry.manifest import Asset, ModelSpec
from rawi.registry.store import METADATA_FILE, Store

SHA = "f" * 40


def _zip_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("encoder.onnx", b"enc")
        zf.writestr("decoder.onnx", b"dec")
    return buf.getvalue()


ZIP = _zip_bytes()
ZIP_SHA = hashlib.sha256(ZIP).hexdigest()


def _spec(**kw: Any) -> ModelSpec:
    base: dict[str, Any] = {
        "name": "tiny",
        "task": "tts",
        "engine": "tiny_voca_onnx",
        "repo": "org/tiny",
        "files": ["onnx/model.onnx"],
    }
    base.update(kw)
    return ModelSpec.model_validate(base)


class FakeHub:
    def __init__(self) -> None:
        self.snapshot_calls: list[dict[str, Any]] = []
        self.raise_on_info: Exception | None = None

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        hub = self

        class FakeApi:
            def __init__(self, token: str | None = None) -> None:
                self.token = token

            def model_info(self, repo: str, revision: str | None = None) -> Any:
                if hub.raise_on_info:
                    raise hub.raise_on_info
                return SimpleNamespace(sha=SHA)

        def fake_snapshot(**kw: Any) -> str:
            hub.snapshot_calls.append(kw)
            target = Path(kw["local_dir"])
            (target / "onnx").mkdir(parents=True, exist_ok=True)
            (target / "onnx" / "model.onnx").write_bytes(b"x" * 1000)
            return str(target)

        monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
        monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot)


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch) -> FakeHub:
    h = FakeHub()
    h.install(monkeypatch)
    return h


@pytest.fixture
def http(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []

    @contextmanager
    def fake_stream(method: str, url: str, **kw: Any) -> Iterator[Any]:
        calls.append(url)
        if "missing" in url:
            raise httpx.ConnectError("boom")
        body = ZIP

        class Resp:
            headers: ClassVar[dict[str, str]] = {"content-length": str(len(body))}

            def raise_for_status(self) -> None:
                pass

            def iter_bytes(self, size: int) -> Iterator[bytes]:
                yield body

        yield Resp()

    monkeypatch.setattr(httpx, "stream", fake_stream)
    return calls


@pytest.fixture
def store(tmp_path: Path) -> Store:
    return Store(tmp_path / "models", hf_token="tok")


def test_pull_writes_metadata_and_lists(store: Store, hub: FakeHub) -> None:
    progress: list[tuple[str, int, int | None]] = []
    local = store.pull(_spec(), progress=lambda *a: progress.append(a))
    assert local.resolved_revision == SHA
    assert local.size_bytes >= 1000
    assert hub.snapshot_calls[0]["revision"] == SHA
    assert hub.snapshot_calls[0]["allow_patterns"] == ["onnx/model.onnx"]
    assert hub.snapshot_calls[0]["token"] == "tok"
    meta = json.loads((store.path("tiny") / METADATA_FILE).read_text())
    assert meta["spec"]["repo"] == "org/tiny"
    assert [m.name for m in store.list()] == ["tiny"]
    assert progress


def test_pull_is_idempotent(store: Store, hub: FakeHub) -> None:
    store.pull(_spec())
    store.pull(_spec())
    assert [m.name for m in store.list()] == ["tiny"]


def test_pull_fetches_and_unpacks_asset_once(store: Store, hub: FakeHub, http: list[str]) -> None:
    asset = Asset(url="https://example.com/ed.zip", sha256=ZIP_SHA, unpack="zip", dest="catt/ed")
    store.pull(_spec(assets=[asset]))
    ed = store.path("tiny") / "catt" / "ed"
    assert (ed / "encoder.onnx").read_bytes() == b"enc"
    assert (ed / "decoder.onnx").read_bytes() == b"dec"
    store.pull(_spec(assets=[asset]))
    assert len(http) == 1  # verified asset is not downloaded again


def test_asset_checksum_mismatch(store: Store, hub: FakeHub, http: list[str]) -> None:
    asset = Asset(url="https://example.com/ed.zip", sha256="0" * 64, unpack="zip", dest="catt/ed")
    with pytest.raises(DownloadError, match="Checksum mismatch"):
        store.pull(_spec(assets=[asset]))
    assert store.get("tiny") is None
    assert not (store.path("tiny") / "catt").exists()


def test_asset_network_error(store: Store, hub: FakeHub, http: list[str]) -> None:
    asset = Asset(url="https://example.com/missing.zip", sha256=ZIP_SHA, dest="catt/ed")
    with pytest.raises(DownloadError) as info:
        store.pull(_spec(assets=[asset]))
    assert info.value.fix


def test_gated_error(store: Store, hub: FakeHub) -> None:
    hub.raise_on_info = GatedRepoError(
        "gated", response=httpx.Response(401, request=httpx.Request("GET", "https://hf.co"))
    )
    with pytest.raises(GatedModelError) as info:
        store.pull(_spec(name="cohere-ar", repo="CohereLabs/x", gated=True))
    assert "https://huggingface.co/CohereLabs/x" in info.value.message
    assert "HF_TOKEN" in info.value.message


def test_missing_extra(store: Store, hub: FakeHub, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("rawi.registry.store.extra_installed", lambda extra: False)
    with pytest.raises(MissingExtraError) as info:
        store.pull(_spec(requires_extra="cohere"))
    assert info.value.fix == 'pip install "rawi-speech[cohere]"'
    assert hub.snapshot_calls == []


def test_remove(store: Store, hub: FakeHub) -> None:
    store.pull(_spec())
    store.remove("tiny")
    assert store.list() == []
    with pytest.raises(ModelNotPulledError):
        store.remove("tiny")


def test_require_not_pulled(store: Store) -> None:
    with pytest.raises(ModelNotPulledError) as info:
        store.require("tiny")
    assert info.value.fix == "rawi pull tiny"


def test_empty_token_is_not_sent(tmp_path: Path) -> None:
    assert Store(tmp_path, hf_token="").hf_token is None
    assert Store(tmp_path, hf_token=" hf_x ").hf_token == "hf_x"
