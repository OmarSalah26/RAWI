from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Point RAWI_HOME at a temp dir and clear config-related env vars for every test."""
    import os

    for key in list(os.environ):
        if key.startswith("RAWI_") or key in {"HF_TOKEN", "OLLAMA_HOST"}:
            monkeypatch.delenv(key, raising=False)
    home = tmp_path / "rawi-home"
    home.mkdir()
    monkeypatch.setenv("RAWI_HOME", str(home))
    yield home
