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
    assert "uv tool install &quot;rawi-speech[cohere]&quot;" in html  # extra, from PyPI
    assert "rawi-speech[nemo] @ git+" in html  # not on PyPI yet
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
    assert '<a href="../models.json">' in text  # models.json sits at the docs site root
    hub.build(tmp_path / "site", redirect="https://example.org/docs/hub/")
    html = (tmp_path / "site" / "index.html").read_text(encoding="utf-8")
    assert "url=https://example.org/docs/hub/" in html
    assert (tmp_path / "site" / "models.json").exists()
    assert not (tmp_path / "site" / "404.html").exists()


def test_hub_sends_old_docs_urls_to_new_site(tmp_path: Path) -> None:
    hub = _hub()
    hub.build(tmp_path, redirect="https://example.org/hub/", docs_moved_to="https://example.org")
    html = (tmp_path / "404.html").read_text(encoding="utf-8")
    assert 'location.replace("https://example.org/" + (m ? m[1] : "")' in html
    assert r"pathname.match(/\/docs\/(.*)$/)" in html
