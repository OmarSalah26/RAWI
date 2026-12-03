"""Real downloads. Run with: uv run pytest -m slow"""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from rawi.cli import app
from rawi.config import get_settings
from rawi.registry.manifest import Registry
from rawi.registry.store import Store

pytestmark = pytest.mark.slow
runner = CliRunner()


def test_pull_list_rm_tiny_voca(isolated_env: Path) -> None:
    r = runner.invoke(app, ["pull", "tiny-voca-ar"])
    assert r.exit_code == 0, r.output

    store = Store(get_settings().models_dir)
    local = store.require("tiny-voca-ar")
    spec = Registry.load().get("tiny-voca-ar")
    assert local.resolved_revision == spec.revision
    assert (local.path / "onnx" / "model.onnx").is_file()
    assert (local.path / "onnx" / "model.json").is_file()
    assert (local.path / "catt" / "ed_model" / "encoder.onnx").is_file()
    assert (local.path / "catt" / "ed_model" / "decoder.onnx").is_file()
    assert not (local.path / "model.safetensors").exists()  # allow_patterns respected
    # Model (~21 MB) + CATT diacritizer (~93 MB unpacked).
    assert local.size_mb < 130, local.size_mb

    # Second pull is a no-op that still succeeds.
    assert runner.invoke(app, ["pull", "tiny-voca-ar"]).exit_code == 0

    assert "tiny-voca-ar" in runner.invoke(app, ["list"]).output
    assert runner.invoke(app, ["rm", "tiny-voca-ar", "--yes"]).exit_code == 0
    assert store.get("tiny-voca-ar") is None
