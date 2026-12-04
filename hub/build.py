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
ENGINES = {
    "tiny_voca_onnx": "Tiny-Voca (ONNX)",
    "tiny_voca_cs_onnx": "Tiny-Voca code-switch (ONNX)",
    "supertonic_onnx": "Supertonic (ONNX)",
    "f5_tts": "F5-TTS",
    "chatterbox": "Chatterbox",
    "voxcpm": "VoxCPM",
    "kokoro": "Kokoro",
    "mlx_audio": "MLX Audio",
    "omnivoice": "OmniVoice",
    "speecht5": "SpeechT5",
    "xtts": "XTTS",
    "faster_whisper": "faster-whisper",
    "cohere_asr": "Cohere ASR",
    "qwen3_asr": "Qwen3-ASR",
}
DIALECTS = {
    "msa": ("MSA", "الفصحى"),
    "gulf": ("Gulf", "الخليجية"),
    "egyptian": ("Egyptian", "المصرية"),
    "levantine": ("Levantine", "الشامية"),
    "maghrebi": ("Maghrebi", "المغاربية"),
    "iraqi": ("Iraqi", "العراقية"),
    "sudanese": ("Sudanese", "السودانية"),
}
NON_COMMERCIAL = ("NC", "CPML", "Research")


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


def _engine(engine: str) -> str:
    return ENGINES.get(engine, engine)


def _engine_buttons(specs: list[ModelSpec]) -> str:
    counts: dict[str, int] = {}
    for spec in specs:
        counts[spec.engine] = counts.get(spec.engine, 0) + 1
    tasks = {spec.engine: spec.task for spec in specs}
    order = sorted(counts, key=lambda e: (tasks[e] != "tts", _engine(e).lower()))
    return "\n".join(
        f'<button type="button" class="md-button" data-engine="{escape(e)}" '
        f'data-task="{tasks[e]}">{escape(_engine(e))} ({counts[e]})</button>'
        for e in order
    )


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
    if spec.license and any(tag in spec.license for tag in NON_COMMERCIAL):
        badges.append(
            '<span class="badge gated" title="Weights are not for commercial use">Non-commercial</span>'
        )
    if spec.requires_extra:
        badges.append(f'<span class="badge extra">rawi[{escape(spec.requires_extra)}]</span>')
    rtf = f"{bench['rtf']:.2f}× real time" if bench and "rtf" in bench else "not measured yet"
    if bench and bench.get("machine"):
        rtf += f" ({escape(str(bench['machine']))})"
    revision = spec.revision if len(spec.revision) < 40 else spec.revision[:7]
    return f"""
<article class="card" data-task="{spec.task}" data-engine="{escape(spec.engine)}" id="{escape(spec.name)}">
  <header>
    <h2><a href="#{escape(spec.name)}">{escape(spec.name)}</a></h2>
    <div class="badges">{"".join(badges)}</div>
  </header>
  <p class="desc">{escape(spec.description_en or "")}</p>
  <p class="desc" lang="ar" dir="rtl">{escape(spec.description_ar or "")}</p>
  {f'<div class="chips">{dialect_chips}</div>' if dialect_chips else ""}
  <dl>
    <dt>Task · <bdi lang="ar">المهمة</bdi></dt><dd>{escape(task_en)} · <bdi lang="ar">{escape(task_ar)}</bdi></dd>
    <dt>Engine</dt><dd>{escape(_engine(spec.engine))} <code>{escape(spec.engine)}</code></dd>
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
/* Top bar and tabs, matching the documentation site. */
.topbar {{ position: sticky; top: 0; z-index: 10; background: #1c1c1e; color: #f6f4f2;
  border-bottom: 1px solid #3a3a3c; }}
.topbar .inner {{ max-width: 1240px; margin: 0 auto; padding: 0 20px; }}
.topbar .row {{ display: flex; align-items: center; justify-content: space-between; gap: 16px;
  height: 48px; }}
.topbar .brand {{ display: flex; align-items: center; gap: 10px; color: #f6f4f2;
  text-decoration: none; font-weight: 700; font-size: 1.05rem; }}
.topbar .brand svg {{ width: 22px; height: 22px; fill: currentColor; }}
.topbar .gh {{ color: #f6f4f2; text-decoration: none; font-size: .85rem; display: flex;
  align-items: center; gap: 8px; opacity: .9; }}
.topbar .gh svg {{ width: 20px; height: 20px; fill: currentColor; }}
.topbar .gh:hover {{ opacity: 1; }}
.topbar nav.tabs {{ display: flex; gap: 22px; overflow-x: auto; white-space: nowrap;
  border-top: 1px solid #3a3a3c; height: 48px; align-items: center; scrollbar-width: none; }}
.topbar nav.tabs a {{ color: #f6f4f2; opacity: .75; text-decoration: none; font-size: .9rem;
  font-weight: 500; }}
.topbar nav.tabs a:hover, .topbar nav.tabs a[aria-current="page"] {{ color: #c09068; opacity: 1; }}
@media (max-width: 600px) {{ .topbar .gh span {{ display: none; }} }}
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
.card[hidden] {{ display: none; }}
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
<div class="topbar"><div class="inner">
  <div class="row">
    <a class="brand" href="docs/"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 10h2v4H3zm4-3h2v10H7zm4-4h2v18h-2zm4 4h2v10h-2zm4 3h2v4h-2z"/></svg><span>Rawi (<bdi lang="ar">راوي</bdi>)</span></a>
    <a class="gh" href="{repo}"><svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg><span>OmarSalah26/RAWI</span></a>
  </div>
  <nav class="tabs" aria-label="Site">
    <a href="docs/">Home</a>
    <a href="./" aria-current="page">Model hub</a>
    <a href="docs/getting-started/installation/">Getting started</a>
    <a href="docs/guides/text-to-speech/">Guides</a>
    <a href="docs/reference/cli/">Reference</a>
    <a href="docs/concepts/architecture/">Concepts</a>
    <a href="docs/contributing/development/">Contributing</a>
    <a href="docs/help/troubleshooting/">Help</a>
    <a href="docs/about/synthetic-voice/">About</a>
    <a href="docs/ar/" lang="ar">العربية</a>
  </nav>
</div></div>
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
---

<!-- Generated by hub/build.py from src/rawi/registry/models.yaml. Do not edit by hand:
     uv run python hub/build.py --docs-page website/docs/hub.md -->

# Model hub

<span dir="rtl">نماذج كلام عربية تعمل على جهازك مباشرة عبر راوي، دون أن يغادر أي صوت حاسوبك.</span>

Every model Rawi can run: {count} in total, {tts} for text to speech and {stt} for speech to
text. Pick one, `rawi pull` it, then use it from the terminal or any OpenAI-compatible app.
For details on each model see the [model catalog](reference/models.md); to add one, see
[Adding a model](contributing/adding-a-model.md).

Use the buttons to narrow the tables by task and engine. Models marked **NC** have
non-commercial or research-only weights.

<div class="rawi-hub" markdown>

<div class="hub-filters" data-group="task">
<span class="label">Task</span>
<button type="button" class="md-button md-button--primary" data-task="all">All ({count})</button>
<button type="button" class="md-button" data-task="tts">Text to speech ({tts})</button>
<button type="button" class="md-button" data-task="stt">Speech to text ({stt})</button>
</div>
<div class="hub-filters" data-group="engine">
<span class="label">Engine</span>
<button type="button" class="md-button md-button--primary" data-engine="all">All engines</button>
{engines}
</div>
<p class="hub-empty" hidden>No model matches these filters.</p>

## Text to speech {{ #text-to-speech data-section="tts" }}

<span dir="rtl">تحويل النص إلى كلام</span>
{{ data-section="tts" }}

<div class="hub-table" data-section="tts">
<table>
<thead><tr><th>Model</th><th>Engine</th><th>Dialects</th><th>Size</th><th>License</th></tr></thead>
<tbody>{tts_rows}
</tbody>
</table>
</div>

## Speech to text {{ #speech-to-text data-section="stt" }}

<span dir="rtl">تحويل الكلام إلى نص</span>
{{ data-section="stt" }}

<div class="hub-table" data-section="stt">
<table>
<thead><tr><th>Model</th><th>Engine</th><th>Dialects</th><th>Size</th><th>License</th></tr></thead>
<tbody>{stt_rows}
</tbody>
</table>
</div>

</div>

---

Generated from [`models.yaml`]({repo}/blob/main/src/rawi/registry/models.yaml) by Rawi
{version}. Machine-readable list: [`models.json`](https://omarsalah26.github.io/RAWI/models.json).
Audio made by text-to-speech models is synthetic; tell your listeners.

<script>
(() => {{
  const hub = document.querySelector(".rawi-hub");
  if (!hub) return;
  const state = {{ task: "all", engine: "all" }};
  const apply = () => {{
    const shown = {{ tts: 0, stt: 0 }};
    hub.querySelectorAll("tr[data-task]").forEach((r) => {{
      const ok = (state.task === "all" || r.dataset.task === state.task) &&
                 (state.engine === "all" || r.dataset.engine === state.engine);
      r.hidden = !ok;
      if (ok) shown[r.dataset.task] += 1;
    }});
    hub.querySelectorAll("[data-section]").forEach((el) => {{
      el.hidden = shown[el.dataset.section] === 0;
    }});
    hub.querySelectorAll('.hub-filters[data-group="engine"] button[data-task]').forEach((b) => {{
      b.hidden = state.task !== "all" && b.dataset.task !== state.task;
    }});
    hub.querySelectorAll(".hub-filters button").forEach((b) => {{
      const group = b.closest(".hub-filters").dataset.group;
      b.classList.toggle("md-button--primary", b.dataset[group] === state[group]);
      b.setAttribute("aria-pressed", String(b.dataset[group] === state[group]));
    }});
    hub.querySelector(".hub-empty").hidden = shown.tts + shown.stt > 0;
  }};
  hub.querySelectorAll(".hub-filters button").forEach((btn) => {{
    btn.addEventListener("click", () => {{
      const group = btn.closest(".hub-filters").dataset.group;
      state[group] = btn.dataset[group];
      if (group === "task" && state.task !== "all") {{
        const eng = hub.querySelector(`button[data-engine="${{state.engine}}"][data-task]`);
        if (eng && eng.dataset.task !== state.task) state.engine = "all";
      }}
      apply();
    }});
  }});
  apply();
}})();
</script>
"""


def row(spec: ModelSpec, bench: dict[str, Any] | None) -> str:
    """One table row of the docs-site hub page."""
    dialects = (
        ", ".join(DIALECTS.get(d, (d, d))[0] for d in (spec.dialects or [])) or "multilingual"
    )
    license_ = escape(spec.license or "see model card")
    if spec.license and any(tag in spec.license for tag in NON_COMMERCIAL):
        license_ += ' <span class="hub-nc" title="Weights are not for commercial use">NC</span>'
    extra = (
        f"<br><small>needs <code>rawi[{escape(spec.requires_extra)}]</code></small>"
        if spec.requires_extra
        else ""
    )
    gated = " <small>gated: needs <code>HF_TOKEN</code></small>" if spec.gated else ""
    speed = ""
    if bench and "rtf" in bench:
        speed = f"<br><small>{bench['rtf']:.2f}× real time</small>"
    return f"""
<tr id="{escape(spec.name)}" data-task="{spec.task}" data-engine="{escape(spec.engine)}">
<td><strong><a href="#{escape(spec.name)}">{escape(spec.name)}</a></strong><br>
{escape(spec.description_en or "")}<br>
<small dir="rtl" lang="ar">{escape(spec.description_ar or "")}</small><br>
<code>rawi pull {escape(spec.name)}</code>{extra}{gated}</td>
<td>{escape(_engine(spec.engine))}</td>
<td>{escape(dialects)}</td>
<td>{escape(_size(spec.size_mb))}{speed}</td>
<td>{license_}<br><small><a href="https://huggingface.co/{escape(spec.repo)}">Hugging Face</a></small></td>
</tr>"""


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
        tts_rows="".join(row(s, bench.get(s.name)) for s in specs if s.task == "tts"),
        stt_rows="".join(row(s, bench.get(s.name)) for s in specs if s.task == "stt"),
        engines=_engine_buttons(specs),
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
