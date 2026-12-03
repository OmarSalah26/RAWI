from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[2]


def _hub() -> ModuleType:
    spec = importlib.util.spec_from_file_location("hub_build", ROOT / "hub" / "build.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_hub_renders_every_model(tmp_path: Path) -> None:
    hub = _hub()
    specs = hub.build(tmp_path, {"tiny-voca-ar": {"rtf": 0.1, "machine": "test"}})
    html = (tmp_path / "index.html").read_text(encoding="utf-8")
    for spec in specs:
        assert f'id="{spec.name}"' in html
        assert f"rawi pull {spec.name}" in html
    assert specs[0].task == "tts"  # TTS first
    assert "0.10× real time (test)" in html
    assert "rawi[cohere] @ git+" in html  # extra install line for cohere-ar
    data = json.loads((tmp_path / "models.json").read_text(encoding="utf-8"))
    assert {m["name"] for m in data["models"]} == {s.name for s in specs}
    assert (tmp_path / ".nojekyll").exists()


def test_hub_escapes_html(tmp_path: Path) -> None:
    hub = _hub()
    from rawi.registry.manifest import ModelSpec

    spec = ModelSpec(
        name="x", task="tts", engine="e", repo="a/b", description_en="<script>alert(1)</script>"
    )
    assert "<script>alert" not in hub.card(spec, None)
