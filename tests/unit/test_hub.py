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
    # extra install line for cohere-ar
    assert "uv tool install &quot;rawi-speech[cohere]&quot;" in html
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


def test_hub_docs_page_and_redirect(tmp_path: Path) -> None:
    hub = _hub()
    page = tmp_path / "hub.md"
    specs = hub.write_docs_page(page, {"cohere-ar": {"rtf": 0.1}})
    text = page.read_text(encoding="utf-8")
    assert text.startswith("---\ntitle: Model hub\n")
    for spec in specs:
        assert f'id="{spec.name}"' in text
        assert f"rawi pull {spec.name}" in text
    assert "0.10× real time" in text
    hub.build(tmp_path / "site", redirect="docs/hub/")
    html = (tmp_path / "site" / "index.html").read_text(encoding="utf-8")
    assert "url=docs/hub/" in html
    assert (tmp_path / "site" / "models.json").exists()


def test_committed_docs_page_lists_every_model() -> None:
    hub = _hub()
    text = (Path(__file__).parents[2] / "website" / "docs" / "hub.md").read_text(encoding="utf-8")
    _, specs = hub._sorted_specs()
    missing = [s.name for s in specs if f'id="{s.name}"' not in text]
    assert not missing, (
        f"website/docs/hub.md is missing {missing}. Regenerate it with: "
        "uv run python hub/build.py --docs-page website/docs/hub.md"
    )
