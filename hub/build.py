"""Render the model registry (src/rawi/registry/models.yaml) into a static, bilingual site.

    uv run python hub/build.py [--out hub/_site]

Writes ``index.html`` (one card per model, Arabic + English, RTL-aware) and ``models.json``.

    uv run python hub/build.py --out hub/_site --docs-page website/docs/hub.md --redirect docs/hub/

With ``--docs-page`` it also writes the same cards as a page of the MkDocs site, so the hub gets
the documentation's header, tabs and search. ``--redirect`` turns ``index.html`` into a redirect
to that page (``models.json`` stays at the site root).
Optional benchmark numbers are read from ``hub/benchmarks.json``:
``{"<model>": {"rtf": 0.12, "machine": "M2 Pro, CPU"}}``.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from typing import Any

from rawi import __version__
from rawi.registry.manifest import ModelSpec, builtin_manifest

HERE = Path(__file__).resolve().parent
REPO_URL = "https://github.com/OmarSalah26/RAWI"

TASKS = {
    "tts": ("Text to speech", "تحويل النص إلى كلام"),
    "stt": ("Speech to text", "تحويل الكلام إلى نص"),
}
DIALECTS = {
    "msa": ("MSA", "الفصحى"),
    "gulf": ("Gulf", "الخليجية"),
    "egyptian": ("Egyptian", "المصرية"),
    "levantine": ("Levantine", "الشامية"),
    "maghrebi": ("Maghrebi", "المغاربية"),
}


def _size(mb: int | None) -> str:
    if not mb:
        return "?"
    return f"{mb / 1000:.1f} GB" if mb >= 1000 else f"{mb} MB"


def _install(spec: ModelSpec) -> str:
    lines = []
    if spec.requires_extra:
        lines.append(f'uv tool install "rawi[{spec.requires_extra}] @ git+{REPO_URL}"')
    if spec.gated:
        lines.append("export HF_TOKEN=hf_...   # after accepting the model terms")
    lines.append(f"rawi pull {spec.name}")
    return "\n".join(lines)


def _languages(spec: ModelSpec) -> str:
    langs = ["multilingual" if lang == "*" else lang for lang in spec.languages]
    return ", ".join(langs) or "?"


def card(spec: ModelSpec, bench: dict[str, Any] | None) -> str:
    task_en, task_ar = TASKS[spec.task]
    dialects = spec.dialects or []
    dialect_chips = "".join(
        f'<span class="chip">{escape(DIALECTS.get(d, (d, d))[0])} · '
        f'<bdi lang="ar">{escape(DIALECTS.get(d, (d, d))[1])}</bdi></span>'
        for d in dialects
    )
    badges = [f'<span class="badge {spec.task}">{escape(task_en)}</span>']
    if spec.gated:
        badges.append('<span class="badge gated" title="Requires accepting terms">Gated</span>')
    if spec.requires_extra:
        badges.append(f'<span class="badge extra">rawi[{escape(spec.requires_extra)}]</span>')
    rtf = f"{bench['rtf']:.2f}× real time" if bench and "rtf" in bench else "not measured yet"
    if bench and bench.get("machine"):
        rtf += f" ({escape(str(bench['machine']))})"
    revision = spec.revision if len(spec.revision) < 40 else spec.revision[:7]
    return f"""
<article class="card" data-task="{spec.task}" id="{escape(spec.name)}">
  <header>
    <h2><a href="#{escape(spec.name)}">{escape(spec.name)}</a></h2>
    <div class="badges">{"".join(badges)}</div>
  </header>
  <p class="desc">{escape(spec.description_en or "")}</p>
  <p class="desc" lang="ar" dir="rtl">{escape(spec.description_ar or "")}</p>
  {f'<div class="chips">{dialect_chips}</div>' if dialect_chips else ""}
  <dl>
    <dt>Task · <bdi lang="ar">المهمة</bdi></dt><dd>{escape(task_en)} · <bdi lang="ar">{escape(task_ar)}</bdi></dd>
    <dt>Languages</dt><dd>{escape(_languages(spec))}</dd>
    <dt>Size · <bdi lang="ar">الحجم</bdi></dt><dd>{escape(_size(spec.size_mb))}</dd>
    <dt>License · <bdi lang="ar">الترخيص</bdi></dt><dd>{escape(spec.license or "see model card")}</dd>
    <dt>Source</dt><dd><a href="https://huggingface.co/{escape(spec.repo)}">{escape(spec.repo)}</a> @ <code>{escape(revision)}</code></dd>
    <dt>Speed</dt><dd>{rtf}</dd>
  </dl>
  <pre><code>{escape(_install(spec))}</code></pre>
</article>"""


PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Rawi models · نماذج راوي</title>
<meta name="description" content="Arabic speech models you can run locally with Rawi.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono&family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&display=swap">
<style>
:root {{
  /* Arabic identity palette: ink, graphite, stone, soft paper, warm paper, copper. */
  --bg: #1c1c1e; --fg: #f6f4f2; --muted: #a29f9a; --card: #242426; --line: #3a3a3c;
  --accent: #c09068; --copper: #a8784f; --tts: #c09068; --stt: #b9b3aa; --warn: #e0a96d;
}}
@media (prefers-color-scheme: light) {{
  :root {{ --bg: #f6f4f2; --fg: #1c1c1e; --muted: #87847f; --card: #ffffff; --line: #d8d6d4;
          --accent: #8c6240; --tts: #8c6240; --stt: #3a3a3c; --warn: #9a5b00; }}
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: var(--bg); color: var(--fg);
       font: 16px/1.7 "IBM Plex Sans Arabic", "Readex Pro", system-ui, -apple-system, sans-serif; }}
[lang="ar"] {{ font-family: "IBM Plex Sans Arabic", "Readex Pro", "Geeza Pro", sans-serif; }}
::selection {{ background: var(--copper); color: #fff; }}
main, header.site, footer {{ max-width: 1100px; margin: 0 auto; padding: 0 20px; }}
header.site {{ padding-top: 64px; padding-bottom: 8px; text-align: center; }}
header.site h1 {{ margin: 0; font-size: clamp(2rem, 5vw, 3.4rem); font-weight: 700; line-height: 1.3; }}
header.site h1 bdi {{ color: var(--copper); font-weight: 700; }}
header.site p {{ color: var(--muted); max-width: 70ch; margin-left: auto; margin-right: auto; }}
header.site p.links a {{ display: inline-block; margin: 4px; padding: 8px 18px; border-radius: 8px;
  border: 1px solid var(--line); color: var(--fg); text-decoration: none; font-weight: 600; }}
header.site p.links a:first-child {{ background: var(--copper); border-color: var(--copper); color: #fff; }}
header.site p.links a:hover {{ border-color: var(--copper); }}
nav.filters {{ display: flex; gap: 8px; margin: 24px 0 28px; flex-wrap: wrap; justify-content: center; }}
nav.filters button {{ border: 1px solid var(--line); background: var(--card); color: var(--fg);
  padding: 6px 14px; border-radius: 999px; cursor: pointer; font: inherit; }}
nav.filters button[aria-pressed="true"] {{ border-color: var(--copper); background: var(--copper); color: #fff; }}
.grid {{ display: grid; gap: 16px; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); }}
.card {{ background: var(--card); border: 1px solid var(--line); border-radius: 8px; padding: 18px;
        display: flex; flex-direction: column; gap: 6px; transition: border-color .15s, transform .15s; }}
.card:hover {{ border-color: var(--copper); transform: translateY(-2px); }}
.card header {{ display: flex; justify-content: space-between; align-items: baseline; gap: 8px;
               flex-wrap: wrap; }}
.card h2 {{ margin: 0; font-size: 1.15rem; font-family: "IBM Plex Mono", ui-monospace, Menlo, monospace; }}
.card h2 a {{ color: inherit; text-decoration: none; }}
.desc {{ margin: 0; }}
.desc[lang="ar"] {{ color: var(--muted); }}
.badges, .chips {{ display: flex; gap: 6px; flex-wrap: wrap; }}
.badge, .chip {{ font-size: .78rem; padding: 2px 8px; border-radius: 999px; border: 1px solid var(--line); }}
.badge.tts {{ color: var(--tts); border-color: currentColor; }}
.badge.stt {{ color: var(--stt); border-color: currentColor; }}
.badge.gated, .badge.extra {{ color: var(--warn); border-color: currentColor; }}
dl {{ display: grid; grid-template-columns: max-content 1fr; gap: 2px 12px; margin: 8px 0;
     font-size: .9rem; }}
dt {{ color: var(--muted); }}
dd {{ margin: 0; overflow-wrap: anywhere; }}
a {{ color: var(--accent); }}
pre {{ margin: auto 0 0; background: var(--bg); border: 1px solid var(--line); border-radius: 8px;
      padding: 10px 12px; overflow-x: auto; font-size: .85rem; }}
footer {{ color: var(--muted); font-size: .85rem; padding-top: 32px; padding-bottom: 48px; }}
</style>
</head>
<body>
<header class="site">
  <h1>Rawi models · <bdi lang="ar">نماذج راوي</bdi></h1>
  <p>Arabic speech models you can run on your own machine with
  <a href="{repo}">Rawi</a>: <code>rawi pull</code> a model, then use it from the terminal or any
  OpenAI-compatible app. No audio leaves your computer.</p>
  <p lang="ar" dir="rtl">نماذج كلام عربية تعمل على جهازك مباشرة عبر راوي، دون أن يغادر أي صوت حاسوبك.</p>
  <p class="links"><a href="docs/">Documentation</a>
  <a href="docs/getting-started/quickstart/">Quick start</a>
  <a href="docs/ar/" lang="ar">التوثيق بالعربية</a>
  <a href="{repo}">GitHub</a></p>
  <nav class="filters" aria-label="Filter by task">
    <button type="button" data-filter="all" aria-pressed="true">All · الكل</button>
    <button type="button" data-filter="tts" aria-pressed="false">Text to speech · نص إلى كلام</button>
    <button type="button" data-filter="stt" aria-pressed="false">Speech to text · كلام إلى نص</button>
  </nav>
</header>
<main><div class="grid">{cards}
</div></main>
<footer>
  {count} models · generated from <a href="{repo}/blob/main/src/rawi/registry/models.yaml">models.yaml</a>
  by Rawi {version} on {date} · <a href="models.json">models.json</a> ·
  <a href="docs/">Documentation</a> ·
  <a href="docs/contributing/adding-a-model/">Add a model</a><br>
  Audio generated by text-to-speech models is synthetic; tell your listeners.
</footer>
<script>
document.querySelectorAll("nav.filters button").forEach((btn) => {{
  btn.addEventListener("click", () => {{
    const f = btn.dataset.filter;
    document.querySelectorAll("nav.filters button").forEach((b) =>
      b.setAttribute("aria-pressed", String(b === btn)));
    document.querySelectorAll(".card").forEach((c) => {{
      c.hidden = f !== "all" && c.dataset.task !== f;
    }});
  }});
}});
</script>
</body>
</html>
"""


DOCS_PAGE = """---
title: Model hub
description: Arabic speech models you can run locally with Rawi.
hide:
  - navigation
  - toc
---

<!-- Generated by hub/build.py from src/rawi/registry/models.yaml. Do not edit by hand:
     uv run python hub/build.py --docs-page website/docs/hub.md -->

# Model hub · <bdi lang="ar">نماذج راوي</bdi>

Arabic speech models you can run on your own machine with Rawi: `rawi pull` a model, then use it
from the terminal or any OpenAI-compatible app. No audio leaves your computer.
{{: .lead }}

<p lang="ar" dir="rtl">نماذج كلام عربية تعمل على جهازك مباشرة عبر راوي، دون أن يغادر أي صوت حاسوبك.</p>

<div class="rawi-hub">
<nav class="filters" aria-label="Filter by task">
  <button type="button" data-filter="all" aria-pressed="true">All · الكل ({count})</button>
  <button type="button" data-filter="tts" aria-pressed="false">Text to speech · نص إلى كلام ({tts})</button>
  <button type="button" data-filter="stt" aria-pressed="false">Speech to text · كلام إلى نص ({stt})</button>
</nav>
<div class="grid">{cards}
</div>
<p class="hub-footer">{count} models · generated from
<a href="{repo}/blob/main/src/rawi/registry/models.yaml">models.yaml</a> by Rawi {version} ·
<a href="../../models.json">models.json</a> · <a href="../contributing/adding-a-model/">Add a model</a><br>
Audio generated by text-to-speech models is synthetic; tell your listeners.</p>
</div>

<script>
document.querySelectorAll(".rawi-hub nav.filters button").forEach((btn) => {{
  btn.addEventListener("click", () => {{
    const f = btn.dataset.filter;
    document.querySelectorAll(".rawi-hub nav.filters button").forEach((b) =>
      b.setAttribute("aria-pressed", String(b === btn)));
    document.querySelectorAll(".rawi-hub .card").forEach((c) => {{
      c.hidden = f !== "all" && c.dataset.task !== f;
    }});
  }});
}});
</script>
"""

REDIRECT = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Rawi models · نماذج راوي</title>
<meta http-equiv="refresh" content="0; url={target}">
<link rel="canonical" href="{target}">
<script>location.replace("{target}" + location.hash);</script>
</head>
<body><p>The Rawi model hub moved to <a href="{target}">{target}</a>.</p></body>
</html>
"""


def _sorted_specs() -> tuple[Any, list[ModelSpec]]:
    manifest = builtin_manifest()
    return manifest, sorted(manifest.models, key=lambda s: (s.task != "tts", s.name))


def write_docs_page(path: Path, benchmarks: dict[str, Any] | None = None) -> list[ModelSpec]:
    """Write the hub as a Markdown page for the MkDocs site (Material header, tabs, search)."""
    _, specs = _sorted_specs()
    bench = benchmarks or {}
    page = DOCS_PAGE.format(
        cards="".join(card(s, bench.get(s.name)) for s in specs),
        count=len(specs),
        tts=sum(s.task == "tts" for s in specs),
        stt=sum(s.task == "stt" for s in specs),
        repo=REPO_URL,
        version=__version__,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    return specs


def build(
    out: Path, benchmarks: dict[str, Any] | None = None, redirect: str | None = None
) -> list[ModelSpec]:
    manifest, specs = _sorted_specs()
    bench = benchmarks or {}
    out.mkdir(parents=True, exist_ok=True)
    html = (
        REDIRECT.format(target=escape(redirect))
        if redirect
        else PAGE.format(
            cards="".join(card(s, bench.get(s.name)) for s in specs),
            count=len(specs),
            repo=REPO_URL,
            version=__version__,
            date=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        )
    )
    (out / "index.html").write_text(html, encoding="utf-8")
    data = {
        "default_tts": manifest.default_tts,
        "default_stt": manifest.default_stt,
        "models": [{**s.model_dump(mode="json"), "benchmark": bench.get(s.name)} for s in specs],
    }
    (out / "models.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out / ".nojekyll").write_text("", encoding="utf-8")
    return specs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=HERE / "_site")
    parser.add_argument("--docs-page", type=Path, help="also write the hub as a MkDocs page")
    parser.add_argument("--redirect", help="make index.html redirect to this URL")
    args = parser.parse_args()
    bench_file = HERE / "benchmarks.json"
    bench = json.loads(bench_file.read_text(encoding="utf-8")) if bench_file.is_file() else None
    specs = build(args.out, bench, redirect=args.redirect)
    print(f"Wrote {args.out / 'index.html'} ({len(specs)} models)")
    if args.docs_page:
        write_docs_page(args.docs_page, bench)
        print(f"Wrote {args.docs_page}")


if __name__ == "__main__":
    main()
