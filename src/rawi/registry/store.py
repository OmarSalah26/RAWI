"""Local model store under ``RAWI_HOME/models/<name>/``.

Each pulled model folder holds the downloaded files plus ``rawi.json`` with the spec,
the resolved commit SHA, size and pull time. ``huggingface_hub`` and ``httpx`` are imported
lazily so the CLI stays fast.
"""

from __future__ import annotations

import builtins
import hashlib
import importlib.util
import json
import shutil
import tempfile
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rawi import __version__
from rawi.errors import DownloadError, GatedModelError, MissingExtraError, ModelNotPulledError
from rawi.registry.manifest import EXTRA_MODULES, Asset, ModelSpec, Registry

METADATA_FILE = "rawi.json"

#: progress(label, done_bytes, total_bytes_or_None)
ProgressFn = Callable[[str, int, int | None], None]


@dataclass(frozen=True)
class LocalModel:
    name: str
    path: Path
    spec: ModelSpec
    resolved_revision: str
    size_bytes: int
    pulled_at: str

    @property
    def size_mb(self) -> float:
        return self.size_bytes / 1_000_000


def extra_installed(extra: str) -> bool:
    return all(importlib.util.find_spec(m) is not None for m in EXTRA_MODULES.get(extra, ()))


def _dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Store:
    def __init__(self, models_dir: Path, hf_token: str | None = None) -> None:
        self.models_dir = models_dir
        # An empty HF_TOKEN (e.g. an unset CI secret) must mean "no token", not "Bearer ".
        self.hf_token = hf_token.strip() if hf_token and hf_token.strip() else None

    # ---- queries -------------------------------------------------------------------------

    def path(self, name: str) -> Path:
        return self.models_dir / name

    def get(self, name: str) -> LocalModel | None:
        meta = self.path(name) / METADATA_FILE
        if not meta.is_file():
            return None
        data: dict[str, Any] = json.loads(meta.read_text(encoding="utf-8"))
        return LocalModel(
            name=name,
            path=self.path(name),
            spec=ModelSpec.model_validate(data["spec"]),
            resolved_revision=data["resolved_revision"],
            size_bytes=int(data["size_bytes"]),
            pulled_at=data["pulled_at"],
        )

    def require(self, name: str) -> LocalModel:
        model = self.get(name)
        if model is None:
            raise ModelNotPulledError(name)
        return model

    def list(self) -> list[LocalModel]:
        if not self.models_dir.is_dir():
            return []
        found = (self.get(p.name) for p in sorted(self.models_dir.iterdir()) if p.is_dir())
        return [m for m in found if m is not None]

    def dependents(self, name: str) -> builtins.list[str]:
        """Downloaded models that need ``name`` as their base model."""
        return [m.name for m in self.list() if m.spec.base_model == name]

    # ---- mutations -----------------------------------------------------------------------

    def remove(self, name: str) -> None:
        path = self.path(name)
        if not (path / METADATA_FILE).is_file() and not path.exists():
            raise ModelNotPulledError(name)
        shutil.rmtree(path)

    def pull(self, spec: ModelSpec, progress: ProgressFn | None = None) -> LocalModel:
        """Download a model (idempotent: files already present are not fetched again)."""
        if spec.requires_extra and not extra_installed(spec.requires_extra):
            raise MissingExtraError(spec.name, spec.requires_extra)
        target = self.path(spec.name)
        target.mkdir(parents=True, exist_ok=True)

        resolved = self._download_hf(spec, target, progress)
        for asset in spec.assets:
            self._download_asset(asset, target, progress)
        if spec.base_model:  # after the adapter: a gated adapter fails before a big download
            self.pull(Registry.load().get(spec.base_model), progress)
        from rawi.engines.factory import engine_class
        from rawi.errors import EngineUnavailableError

        try:
            setup = engine_class(spec.engine).after_pull
        except EngineUnavailableError:
            setup = None  # a model for a newer Rawi: pulling still works
        if setup is not None:
            setup(spec, target)

        meta = {
            "name": spec.name,
            "spec": spec.model_dump(mode="json"),
            "resolved_revision": resolved,
            "size_bytes": _dir_size(target),
            "pulled_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "rawi_version": __version__,
        }
        (target / METADATA_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
        model = self.get(spec.name)
        assert model is not None
        return model

    # ---- internals -----------------------------------------------------------------------

    def _download_hf(self, spec: ModelSpec, target: Path, progress: ProgressFn | None) -> str:
        from huggingface_hub import HfApi, snapshot_download
        from huggingface_hub.errors import (
            GatedRepoError,
            HfHubHTTPError,
            RepositoryNotFoundError,
            RevisionNotFoundError,
        )

        label = f"{spec.repo}@{spec.revision[:12]}"
        try:
            info = HfApi(token=self.hf_token).model_info(spec.repo, revision=spec.revision)
            sha = info.sha or spec.revision
            if progress:
                progress(label, 0, None)
            snapshot_download(
                repo_id=spec.repo,
                revision=sha,
                allow_patterns=spec.files,
                local_dir=target,
                token=self.hf_token,
            )
        except GatedRepoError as exc:
            raise GatedModelError(spec.name, spec.repo) from exc
        except RevisionNotFoundError as exc:
            raise DownloadError(
                f"Revision '{spec.revision}' does not exist in {spec.repo}.",
                fix=f"rawi pull {spec.name}",
            ) from exc
        except RepositoryNotFoundError as exc:
            # HF answers 401 for gated or private repos without a valid token.
            if spec.gated:
                raise GatedModelError(spec.name, spec.repo) from exc
            raise DownloadError(
                f"Repository {spec.repo} was not found on Hugging Face.",
                fix="rawi models",
            ) from exc
        except HfHubHTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            if status in (401, 403):
                raise GatedModelError(spec.name, spec.repo) from exc
            raise DownloadError(
                f"Downloading {spec.repo} failed: {exc}",
                fix=f"Check your connection and retry: rawi pull {spec.name}",
            ) from exc
        if progress:
            progress(label, 1, 1)
        return sha

    def _download_asset(self, asset: Asset, target: Path, progress: ProgressFn | None) -> None:
        dest = target / asset.dest
        stamp = dest / ".rawi-asset"
        if stamp.is_file() and stamp.read_text().strip() == asset.sha256:
            return  # already fetched and verified
        import httpx

        label = asset.url.rsplit("/", 1)[-1]
        with tempfile.TemporaryDirectory(dir=target) as tmp:
            tmp_file = Path(tmp) / label
            try:
                with httpx.stream("GET", asset.url, follow_redirects=True, timeout=60) as resp:
                    resp.raise_for_status()
                    total = int(resp.headers.get("content-length", 0)) or None
                    done = 0
                    with tmp_file.open("wb") as f:
                        for chunk in resp.iter_bytes(1 << 20):
                            f.write(chunk)
                            done += len(chunk)
                            if progress:
                                progress(label, done, total)
            except httpx.HTTPError as exc:
                raise DownloadError(
                    f"Downloading {asset.url} failed: {exc}",
                    fix="Check your connection and run the same rawi pull again",
                ) from exc
            digest = _sha256(tmp_file)
            if digest != asset.sha256:
                raise DownloadError(
                    f"Checksum mismatch for {asset.url}: expected {asset.sha256}, got {digest}.",
                    fix="Retry the pull; if it keeps failing, report it at "
                    "https://github.com/OmarSalah26/RAWI/issues",
                )
            if dest.exists():
                shutil.rmtree(dest)
            dest.mkdir(parents=True)
            if asset.unpack == "zip":
                with zipfile.ZipFile(tmp_file) as zf:
                    for member in zf.namelist():
                        resolved = (dest / member).resolve()
                        if not resolved.is_relative_to(dest.resolve()):
                            raise DownloadError(
                                f"Archive {label} contains an unsafe path: {member}",
                                fix="Report this at https://github.com/OmarSalah26/RAWI/issues",
                            )
                    zf.extractall(dest)
            else:
                shutil.move(str(tmp_file), dest / label)
        stamp.write_text(asset.sha256)
