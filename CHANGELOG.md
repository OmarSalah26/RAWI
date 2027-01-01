# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Masry-Speech (MLOps MENA)
- New TTS model `masry-speech` (MLOpsMENA/Masry-Speech, Apache-2.0, gated with automatic approval):
  Egyptian Arabic with English words mixed in, 48 kHz. It is a 72 MB LoRA adapter on VoxCPM 2 and
  uses the existing `voxcpm` extra. Numbers, times, money and percentages are read in Egyptian by
  the model's own normalizer. Voices: `masry` (default, follows one of the model's published
  samples so the voice stays the same between sentences), `auto` (the model picks one), or a
  description in parentheses as with `voxcpm2`.
- New engine `masry_speech`; it refuses to run if any adapter weight did not load (the `voxcpm`
  package only prints a line and plays the plain base model).
- New manifest field `base_model`: `rawi pull masry-speech` also pulls `voxcpm2` and shares it, so
  the 5 GB base is stored once. `rawi rm` says when another model needs the one being deleted, and
  points at a base model left behind.
- CI runs the adapter path on the real VoxCPM 2 with a stand-in adapter; the real adapter needs an
  `HF_TOKEN` secret with the model's terms accepted.

### Models requested 2026-12-10
- `cohere-transcribe-2-nano` (CohereLabs/cohere-transcribe-2.0-nano, Apache-2.0, ungated):
  Cohere Transcribe 2 Nano, 456M parameters (about 0.9 GB), with the same features as
  `cohere-transcribe-2` (14 languages, language detection, `transcript_mode`). Same
  architecture, so it runs on the existing `cohere2_asr` engine and `cohere` extra
  (transformers >= 5.27). Open Universal Arabic ASR Leaderboard WER 22.29 (the 2B model:
  19.96). The `cohere-transcribe-2` CI job now runs a real round trip for both models.

### Models requested 2026-12-09
- `cohere-transcribe-2` (CohereLabs/cohere-transcribe-2.0, Apache-2.0, ungated): the successor
  of Cohere Transcribe, 14 languages with Arabic, language detection, verbatim or clean
  transcripts (`transcript_mode`). New engine `cohere2_asr` on the existing `cohere` extra; it
  needs transformers >= 5.27 (what a fresh install gets) and says how to upgrade otherwise. The
  extra's floor stays lower because 5.27 needs huggingface-hub 2.4, which `f5` can't share.
  CI job `cohere-transcribe-2` runs a real tiny-voca-ar round trip.
- `egytalk-aura` (NAMAA-Space/EgyTalk-AURA-v1, Apache-2.0): Gemma 4 E4B fine-tune (8B) for
  Egyptian Arabic that returns a transcript with `Speaker N:` turns plus an audio analysis
  (speaker count, gender, age group, speaking rate, emotion, overlap, noise, code-switching).
  New engine `gemma4_aura` and extra `aura` (transformers >= 5.17, which the model's remote
  code targets; its audio encoder is unchanged through 5.27). Mocked unit tests only: the model needs about 16 GB, more than a CI runner.
- `tiny-voca-arz-en` (oddadmix/tiny-voca-neural-egyptian-code-switching, Apache-2.0): Egyptian
  Arabic with English words mixed in, female and male voices, tiny-voca-neural (neural
  generator). New engine `tiny_voca_neural_onnx` on onnxruntime; its front end is the model's
  own `code/` (pinned with the weights). `rawi pull` compiles the bundled Cairene espeak-ng fork
  (GPL-3.0) once through a new `Engine.after_pull` hook; it needs CMake and a C compiler
  (macOS, Linux; not Windows yet). Pitch shifting is not supported by this model.
- New error `DependencyVersionError` (`dependency_version`) when an installed package is too
  old for a model, with the upgrade command.
- `TranscriptResult.analysis`: optional per-piece annotations. The API's `verbose_json` and
  `rawi run --format json` include it as `analysis` when a model gives it.

### TinyASR (Telegram)
- New STT model `tinyasr-ar` (TelegramMessenger/TinyASR, Apache-2.0): 34 MB, Arabic and its
  dialects on the CPU, with punctuation and segment timestamps. Works with the base install.
- `--language` / `language` takes `ar` or a dialect code: `ar-EG`, `ar-Levantine`, `ar-Gulf`,
  `ar-IQ`, `ar-MA`, `ar-DZ`, `ar-TN`, `ar-LY`, `ar-SD`, `ar-YE`, `ar-MR`. The API's `prompt` is
  passed as context (names and terms to favour).
- New engine `tinyasr`: runs the author's WebAssembly build in-process with `wasmtime`, a new core
  dependency, so no Rust toolchain or native library is needed.

### Fixed
- `rawi-speech[voxcpm]` (`voxcpm2`) and `rawi-speech[nemo]` (`egytalk-asr`) failed to load with
  PyTorch 2.16, which removed `torch.jit.script`. Both extras now ask for `torch<2.16`.
- CI: the `cohere-transcribe-2` job passed while skipping its tests (the `cohere` extra was only
  partly installed). It now runs both real round trips, and fails if it cannot.

### Easier model lists and a CLI guide
- `rawi models` on its own now lists every model you can download (it used to print help).
  `rawi models available` still works. Both take `--task tts` or `--task stt` (`-t`).
- `rawi list` takes the same `--task` filter. Both tables end with hints: `rawi models` points to
  `rawi pull <name>`, `rawi show <name>` and `rawi list`; `rawi list` points back to `rawi models`.
- The banner names both: `rawi models` (all you can download) and `rawi list` (the ones you have).
- Error fixes that said `rawi models available` now say `rawi models`.
- New `docs/CLI.md`: every command, task first ("I want to…"), with options, prompts, errors
  and exit codes. Linked from the README.

## [0.1.1] - 2026-12-06

### Docs: install from PyPI
- Every install command now uses the PyPI package directly: `uv tool install rawi-speech`,
  `pipx install rawi-speech`, `uv tool install "rawi-speech[qwen]"`, instead of
  `"rawi-speech @ git+https://github.com/OmarSalah26/RAWI"`. Covers the README, `docs/INSTALL.md`,
  the Hugging Face org card and the model hub cards (`hub/build.py`). The documentation website
  now lives in OmarSalah26/RAWI-docs and needs the same change there.
- Removed the "not on PyPI yet" notes and the Windows Git install that was only needed for
  GitHub installs. `qwencleo` and `nemo` (`qwencleo-asr`, `egytalk-asr`) are marked as arriving
  in the release after 0.1.0. `docs/RELEASING.md`: TestPyPI step uses `rawi-speech==0.1.0rc1`,
  and the finished "After the first release" step is removed.

### Docs site moved to RAWI-docs
- The MkDocs documentation site moved from `website/` to its own repository,
  [OmarSalah26/RAWI-docs](https://github.com/OmarSalah26/RAWI-docs), with its git history, and is
  now served at <https://omarsalah26.github.io/RAWI-docs/>. RAWI-docs regenerates the model hub
  page from this repo's `models.yaml` on every build and once a day.
- `website/` and the `docs-site.yml` workflow are removed. `hub.yml` now only publishes
  `/RAWI/` (redirect to the hub on RAWI-docs), `/RAWI/models.json`, and a `404.html` that sends
  old `/RAWI/docs/<page>` links to the same page on RAWI-docs.
- `hub/build.py`: new `--docs-moved-to`; the hub docs page links `../models.json` (site root
  of RAWI-docs). The test that read `website/docs/hub.md` is gone; the page is checked where it
  lives now.
- README, `pyproject.toml` (Documentation URL) and the Hugging Face org card link to the new site.

### Docs: shorter README
- README cut from 796 to 266 lines. It keeps the essentials: why Rawi, install (pip with a venv
  and requirements.txt, or uv), the extras table, quick start, 8 highlighted models, the OpenAI
  SDK and LiveKit snippets, Docker, development, the synthetic-voice note and a short Arabic
  section. Details now live on the documentation website and are linked.
- Website: new guide `guides/livekit.md` (complete agent and tips), and a "pip, a virtual
  environment and requirements.txt" section on the installation page, which also now says
  Rawi is on PyPI. Model count corrected to 37 (27 TTS, 10 STT).

### Docs: LiveKit voice agent
- README, "Use it from your apps": new "LiveKit voice agent" part. It shows Rawi as the `stt`
  (`whisper-turbo`) and `tts` (`tiny-voca-ar`, raw `pcm`) of LiveKit Agents' OpenAI plugin, a
  complete `agent.py` (`console` and `dev` modes), and notes on the separate LLM (or Ollama),
  why the VAD is needed, the pcm sample rate, and reaching Rawi from Docker. Checked against
  `livekit-agents` 1.9.1: TTS to STT through `rawi serve` returns the spoken sentence.

### Docs: install with pip
- README: new "Install with pip, a venv and requirements.txt" section (English and Arabic):
  create a virtual environment, activate it (macOS/Linux, PowerShell, Command Prompt), put
  `rawi-speech==0.1.0` in `requirements.txt` and `pip install -r requirements.txt`, plus extras,
  updating and uninstalling. The status notes now say Rawi is on PyPI as `rawi-speech`.

### CLI banner
- Running `rawi` or `rawi --help` now prints a RAWI ASCII logo between dashed rules, the
  version and a short getting-started line, then the help (new `rawi/banner.py`, no new
  dependency). Subcommand help (`rawi run --help`) and every command's output are unchanged.
- Yes/no questions (pull a missing model, install an extra, delete a model) use the same
  style: `? Pull tiny-voca-ar now? [Y/n]`, label in blue, default answer in green, on stderr
  (new `rawi/ui.py`). Enter takes the default; "Pull it now?" now defaults to yes.

### Install missing extras from the CLI
- `rawi pull <model>` (and `rawi run` when it runs the model in-process) now notices when the
  model needs an extra that isn't installed, or is installed in a version that's too old. It
  prints the packages and the exact command, `uv pip install --python <this python> ...` (or
  `python -m pip install ...` without uv), and runs it after you say yes. `--yes` skips the
  question; saying no gives the old error with the manual `pip install "rawi-speech[extra]"`.
- The requirements are read from Rawi's own package metadata (new `rawi/extras.py`), so new
  extras need no code change. Only the extra's packages are installed, never `rawi-speech`
  itself, so a development (editable) install stays editable. The server never installs.
- New error `InstallError` (code `install_failed`) when the install fails or isn't possible.
- Fix: error messages whose fix contained brackets lost them, because Rich read them as markup
  (`pip install "rawi-speech[qwen]"` was shown as `pip install "rawi-speech"`).

### Egyptian Arabic STT models
- `qwencleo-asr` (mohammedaly22/QwenCleo-ASR, Apache-2.0): Qwen3-ASR-1.7B fine-tuned for
  Egyptian Arabic and Arabic-English code-switching. New engine `qwen_asr_pkg` (the qwen-asr
  package, for checkpoints in the original Qwen3-ASR layout) and extra `qwencleo`, which pins
  transformers 4.57.6 and so conflicts with `qwen`, `cohere`, `sirocco`, `omnivoice`, `mlx`.
- `egytalk-asr` (NAMAA-Space/EgypTalk-ASR-v2, CC-BY-4.0): FastConformer Hybrid fine-tuned on
  200+ hours of Egyptian speech. New engine `nemo_asr` (NVIDIA NeMo) and extra `nemo`.
- Both engines share `engines/stt/torch_base.py` (extra check, CUDA → MPS → CPU fallback,
  silence trimming, splitting long audio at quiet points).
- CI job `egyptian-asr` runs a real tiny-voca-ar round trip for each.
- Docker: the `cohere` image no longer copies its venv over the base image's. The new lock
  gives the base install an older `tokenizers`, and its leftover metadata broke `transformers`.

## [0.1.0] - 2026-12-05

### Packaging for PyPI
- The PyPI package is named **`rawi-speech`** (`rawi` was not available on PyPI). Only install
  commands change (`pip install rawi-speech`, `"rawi-speech[qwen]"`, `"rawi-speech @ git+..."`),
  including the fix commands in error messages. The project, the `rawi` command and
  `import rawi` keep the name Rawi.
- Version 0.1.0, ready for the first PyPI release. The version now lives only in
  `src/rawi/__init__.py`; `pyproject.toml` reads it from there.
- New workflow `.github/workflows/publish.yml`: a `v*` tag builds and uploads to PyPI with
  Trusted Publishing (no tokens); running it by hand uploads to TestPyPI. It refuses a tag that
  doesn't match `__version__`.
- New `docs/RELEASING.md`: one-time PyPI setup, practice run, release steps, troubleshooting.
- The sdist now holds only code, tests and the files PyPI shows (no lock file, website, hub or
  local audio). Added project links (docs, changelog, issues) and classifiers.
- README links and the poster use full URLs, so they also work on the PyPI page.
- `.gitignore`: removed leftover merge-conflict markers.

### README
- New poster banner (`docs/assets/rawi-poster.svg`) in the docs-site palette, with badges and
  quick links.
- Step-by-step installation (requirements, macOS/Linux, verify, first model, extras, update and
  uninstall), a "How it works" diagram, and the Arabic section now has install steps too.
- Model table split into base-install TTS, optional-extra TTS and STT; removed rows that were
  listed twice.
- Windows install steps: uv, ffmpeg and Git with winget, then the same `uv tool install` as
  macOS and Linux, in English and Arabic.
- Docs site and `docs/INSTALL.md`: the same native Windows steps (installation page with uv and
  pipx tabs, Arabic quickstart, FAQ, home page), replacing "not tested, use Docker or WSL 2".

### Streaming TTS for every model
- `/v1/audio/speech` streams on request for every TTS model; non-streaming stays the default.
  `"stream": true` sends raw audio by chunked transfer (`wav`, `pcm`, and now `mp3` and `aac`).
  OpenAI's `"stream_format": "sse"` sends `speech.audio.delta` events with base64 audio, then
  `speech.audio.done`. `flac`/`opus` with streaming return a clear 400 error instead of quietly
  not streaming.
- Streaming cuts sentences longer than 50 characters at commas and sends each clause as soon as
  it is ready, so the first audio no longer waits for a whole long sentence. The pause between
  pieces goes in front of the next piece, so streams never end in silence.
- New `rawi.engines.base.stream_pieces` and `rawi.text.arabic.split_clauses`. Engines that only
  implement `synthesize` now stream through a generic sentence/clause fallback.
- New header `X-Rawi-First-Chunk-Ms` on streaming responses. Each streamed piece carries only
  the warnings that are new since the previous piece.
- Docs: API reference (streaming section, SSE format), TTS guide, adding-a-model guide.

### Sirocco-ASR-v1
- New STT model `sirocco-asr` (AI71ai/Sirocco-ASR-v1 @ `9a34ecf`), first on the Open Universal
  Arabic ASR Leaderboard (average WER 19.35). **CC-BY-NC-4.0: non-commercial use only.**
- New engine `sirocco_asr` and extra `rawi[sirocco]` (torch, transformers ≥ 5.14.1). The model's
  decoder is the repo's own `modeling_hybrid.py`, loaded with `trust_remote_code` from the pinned
  commit in the local model folder. CUDA → MPS → CPU fallback; `digits`/`latin` options.
- CI job `integration / sirocco-asr (CPU torch)`: tiny-voca → Sirocco round trip.
- Docs: model catalog, STT guide, installation extras, licenses, hub page, Arabic pages, README.

### Model hub inside the docs site
- The model hub is now a page of the documentation site (`/RAWI/docs/hub/`), so it has the same
  header, tabs, search and light/dark toggle as every other page. `hub/build.py --docs-page`
  generates `website/docs/hub.md` from `models.yaml`, and `--redirect` turns the old address
  (`/RAWI/`) into a redirect to it. `models.json` stays at `/RAWI/models.json`.
- Hub filters now work (cards were never hidden because `display: flex` beat `[hidden]`), and a
  second row filters by engine. Each card shows its engine.
- Docs cover the 12 non-commercial Arena models (`habibi`, `habibi-sau`, `habibi-uae`,
  `arabic-f5`, `xtts-v2`, `fasih`, `speecht5-ar`, `omnivoice`, `voxtral-tts`, `higgs-tts-3`,
  `fish-s2-pro`, `moss-tts-nano`), the `xtts`, `speecht5`, `omnivoice` and `mlx_audio` engines
  and their extras: model catalog, TTS guide, installation, architecture, adding a model, FAQ,
  licenses, home page and the Arabic models page.

### Docs: new models and engines
- Documentation site and README updated for the 12 TTS models added since the docs were
  written (`tiny-voca-ar-en`, `nabra`, `silma-tts`, five `habibi-*`, `chatterbox-ar`, `lahgtna`,
  `lahgtna-v0`, `voxcpm2`), the `tiny_voca_cs_onnx`, `f5_tts`, `chatterbox`, `voxcpm` and `kokoro`
  engines, and the `f5`, `chatterbox`, `voxcpm` and `kokoro` extras (including how to run
  Chatterbox in its own environment). Model catalog, TTS guide, installation, home page, API
  speed ranges, architecture, adding a model, FAQ, licenses and the Arabic pages.
### Model hub navigation bar
- The hub page now has the same top bar and tabs as the documentation site (Home, Model hub,
  Getting started, Guides, Reference, Concepts, Contributing, Help, About, العربية, GitHub).

### Website design: Arabic identity
- Docs site and model hub restyled with an Arabic-identity palette (ink `#1c1c1e`, graphite
  `#3a3a3c`, copper `#a8784f`, warm paper `#f6f4f2`) and IBM Plex Sans Arabic. Dark (ink) is the
  default with a warm-paper light mode; copper buttons, section rules and accents; an Arabic-first
  hero on the docs home page; buttons for the docs on the hub page.

### Arabic TTS Arena models
- Eleven TTS models from the Arabic TTS Arena with MIT/Apache-2.0 weights, on four new PyTorch
  engines that share `engines/tts/torch_base.py` (extra check, CUDA → MPS → CPU fallback,
  numbers read in Arabic, sentence-by-sentence streaming, `seed` option):
  - `chatterbox` engine (`rawi[chatterbox]`): `chatterbox-ar` (Chatterbox Multilingual V3),
    `lahgtna` and `lahgtna-v0` (dialect fine-tunes).
  - `voxcpm` engine (`rawi[voxcpm]`): `voxcpm2`, voices `male`, `female`, `narrator`, `news`
    or any `"(description)"`.
  - `f5_tts` engine (`rawi[f5]`): `silma-tts` and `habibi-msa`, `habibi-egy`, `habibi-irq`,
    `habibi-mar`, `habibi-alg`. Reference clips and the Vocos vocoder download as assets.
  - `kokoro` engine (`rawi[kokoro]`): `nabra` (Nabra-82M), CATT + espeak-ng front end.
- The new extras are declared as uv conflicts where their pins clash (Chatterbox pins
  torch 2.6 / transformers 5.2).
- Closed/API-only Arena models are listed as not addable in the plan (§1.1d).
- Plan change: Kokoro/espeak-ng (GPL) and cloning-based F5 models, skipped in §1.1c, are now in,
  each behind an optional extra.
- Fix: the `cohere` Docker image read the first torch version in `uv.lock` (now Chatterbox's
  2.6.0); it now takes torch's pin from the cohere export.
- Fix: `nabra` produced noise. The checkpoint uses the parametrized weight norm of the Kokoro
  fork it was trained with, which PyPI `kokoro` silently skipped (`strict=False`); the engine now
  converts it once to the legacy names (`kokoro_arabic.rawi.pth`).
- Fix: Chatterbox failed to load because its watermarker (resemble-perth) imports
  `pkg_resources`, removed in setuptools 81; the extra now pins `setuptools<81`.
### Arabic TTS Arena models, non-commercial licenses
- Twelve more Arena models whose weights are non-commercial (or Apple Silicon only), each
  marked by its `license`:
  - `f5_tts`: `habibi` (Unified; the voice picks the dialect: `msa`, `najdi`, `uae`, `egy`,
    `irq`, `mar`, `alg`), `habibi-sau` (`najdi`, `hijazi`, `gulf`), `habibi-uae`, and
    `arabic-f5` (Arabic F5-TTS v2, new `f5_base_arabic` arch). F5 models can now have several
    voices, each with its own reference clip (`ref_audio:<voice>`).
  - New `xtts` engine (`rawi[xtts]`): `xtts-v2` (any built-in speaker name works as the voice)
    and `fasih`.
  - New `speecht5` engine (`rawi[speecht5]`): `speecht5-ar`.
  - New `omnivoice` engine (`rawi[omnivoice]`): `omnivoice`, voices from tag lists.
  - New `mlx_audio` engine (`rawi[mlx]`, Mac with Apple Silicon only): `voxtral-tts`,
    `higgs-tts-3`, `fish-s2-pro`, `moss-tts-nano`.
- The torch engine base now leaves the framework to a `_devices()` / `_seed()` hook, so the MLX
  engine shares the sentence splitting and streaming.
- CI: new arena jobs for `xtts`, `speecht5`, `omnivoice`, `habibi` + `arabic-f5`, and an
  Apple Silicon job for `voxtral-tts`.
- After the first real CI run: `voxtral-tts` now uses the 4-bit MLX conversion (2.5 GB instead
  of 8 GB, fits 8 GB Macs and the CI runner); `moss-tts-nano` was removed (no recognizable Arabic,
  CER 0.8); the `xtts` extra installs `coqui-tts[codec]` (torchcodec, needed with torch >= 2.9).
- Main CI follow-ups: `habibi` and `arabic-f5` round trip at CER 0.000; the XTTS engine no longer
  chains `Xtts.eval()` (it returns None), and the `mlx` extra requires `mistral-common>=1.13`
  (Voxtral's `tekken.json` uses `voice_num_audio_tokens`).
### Documentation on GitHub Pages
- The model hub deploy (`hub.yml`) now also builds the MkDocs site from `website/` and publishes
  it at https://omarsalah26.github.io/RAWI/docs/. The hub page links to it, and the README's
  documentation links point there.
### Models
- New TTS model `tiny-voca-ar-en` (`oddadmix/tiny-voca-arabic-code-switching`, Apache-2.0,
  ~115 MB): Modern Standard Arabic with English words mixed in (`اجتماع الـ team على Zoom`),
  voices `arcs_male` (default) and `arcs_female`.
- New engine `tiny_voca_cs_onnx` (`TinyVocaCodeSwitchEngine`): same ONNX contract as tiny-voca,
  with the model's code-switching front end. English is read by dizione, the article written
  `الـ` before an English word is kept, and digits inside English names (`iPhone 15`) stay English.
- `TinyVocaEngine` gets a `front_end` module attribute and a `_configure_front_end()` hook.
- Vendored `dizione` (English phonemizer, NumPy only) and the model's `text.py` in
  `src/rawi/vendor/`; `scripts/vendor_tiny_voca_cs.py` re-vendors them at a pinned commit and
  checks the front-end fingerprint against `onnx/model.json`.

### README
- Rewritten for the current release: features, install with the `qwen`/`cohere`/`all` extras,
  quick start, all 11 built-in models, OpenAI SDK/curl/Open WebUI usage, Docker, a docs index
  (including the documentation website on the `rawi-documentation` branch), and a fuller Arabic
  section with the model table.

### M6 — Hub, docs & community
- `docs/API.md`: every route with curl and Python examples in Arabic, the error table, streaming,
  and Open WebUI setup.
- `docs/MODELS.md`: how to add a model (checks, manifest entry tried in `models.local.yaml`, an
  engine template, extras, vendoring, tests, PR checklist). A unit test runs its YAML and engine
  examples so the guide can't drift from the code.
- `docs/ARCHITECTURE.md`: STT, server/manager, packaging and hub sections.
- `hub/build.py`: renders `models.yaml` into a static bilingual (RTL-aware) site with one card per
  model (task, dialects, size, license, pinned source, install command, benchmark placeholder fed
  by an optional `hub/benchmarks.json`) and `models.json`; light/dark, task filter.
  `.github/workflows/hub.yml` deploys it to GitHub Pages.
- `hub/huggingface/README.md`: draft organization card for the Hugging Face org.
- README: three-command quick start, model table, Open WebUI setup, links to the docs and hub.

### Plan changes (M6)
- The hub uses plain Python string templates (no Jinja dependency).
- The Hugging Face organization is not created by this PR: creating it and enabling GitHub Pages
  are repository-owner steps (see the PR).

### Documentation website
- New MkDocs (Material) site in `website/`: home page, installation (macOS with uv/Homebrew,
  pipx, Linux, Docker, the `cohere`/`qwen` extras and `HF_TOKEN`), quick start, guides (text to
  speech, speech to text, server, Docker, Open WebUI, OpenAI SDKs and other clients), reference
  (CLI, HTTP API, model catalog, configuration, errors), architecture, contributing (development
  setup, adding a model), troubleshooting, FAQ, synthetic-voice disclosure, licenses, and Arabic
  pages (overview, install and quick start, models). Commands and fields checked against
  `src/rawi/cli.py`, `config.py`, `server/` and `models.yaml`.
- `.github/workflows/docs-site.yml` builds the site with `mkdocs build --strict` on PRs.

### Leaderboard models
- New STT models on the existing faster-whisper engine, picked from the Open Universal Arabic ASR
  Leaderboard: `whisper-large-v3` (`Systran/faster-whisper-large-v3`, avg WER 36.86 vs 40.05 for
  turbo, ~3.1 GB) and `whisper-medium` (`Systran/faster-whisper-medium`, ~1.5 GB). Both MIT, ungated.
- New TTS model `supertonic-3` (`Supertone/supertonic-3`, #2 for Arabic on the Open TTS
  Leaderboard, WER 4.45) on a new `supertonic_onnx` engine: four ONNX graphs on CPU, 44.1 kHz,
  ten preset voices (`M1`-`M5`, `F1`-`F5`), 31 languages (`language` option, default `ar`),
  `steps` (default 8) and `seed` options, numbers spelled out for Arabic, text chunked at
  300 characters. Front end vendored from `supertone-inc/supertonic` (MIT); weights OpenRAIL-M,
  ~400 MB. Custom voice styles (voice cloning) are not supported.
- New STT model `qwen3-asr` (`Qwen/Qwen3-ASR-1.7B-hf`, Apache-2.0, ungated, ~4.1 GB; avg WER
  33.36 on the Arabic ASR leaderboard) on a new `qwen3_asr` engine (transformers-native, needs
  the new `rawi[qwen]` extra with `transformers>=5.13`). Forced or auto-detected language,
  recordings split at quiet points into pieces of at most 60 s, CUDA → MPS → CPU fallback.
  CI job `integration / qwen3-asr` installs CPU torch and runs the round trip.
- Second batch from a wider Hugging Face search, all on existing engines, Apache-2.0, ungated:
  - `tiny-voca-ar-v2` (`oddadmix/tiny-voca-arabic-v2.1`, ~110 MB): eight MSA voices (`a000`,
    `am6`, `nf2`, `nm2`, `sf1`, `sm3`, `pf4`, `pm2`, or `0`-`7`), same front end as `tiny-voca-ar`.
  - `tiny-voca-saudi` (`Messam174/tiny-voca-arabic-TTS-saudi`): Saudi dialect, one male voice.
  - `whisper-dialectal` (`SohailElsek/whisper-large-v3-arabic-dialectal-v2-ct2`, ~3.1 GB): CT2
    conversion of `oddadmix/whisper-large-v3-arabic-dialectal-v2`, fine-tuned on 13 dialects.
  - New manifest field `options` (per-model engine defaults) and tiny-voca option `case_endings`
    (default true). `tiny-voca-saudi` sets it to false, which drops the optional MSA case endings
    the way the model author's dialect ("colloquial") reading does. Per call it can be overridden.
    The author's pitch smoothing (PyTorch path only) and denoising are not ported.
- `whisper-small` is now pinned to a commit SHA; a test checks every built-in model is pinned.

### M5 — Packaging: Docker + macOS
- `docker/Dockerfile`: multi-stage, `python:3.11-slim`, locked deps via `uv sync --frozen
  --no-dev`, ffmpeg, non-root `rawi` user (uid 1000), `RAWI_HOME=/data` volume,
  `RAWI_HOST=0.0.0.0`, `HEALTHCHECK` on `/health`, port 11435, `ENTRYPOINT ["rawi"]` with
  `CMD ["serve"]` (so `docker run … rawi pull …` works). Base image ≈ 190 MB compressed.
- `--target cohere`: adds `rawi[cohere]` with CPU-only PyTorch (same version as `uv.lock`).
- `docker/docker-compose.yml`: persistent volume, optional `HF_TOKEN`/`RAWI_API_KEY`, and an
  Open WebUI service (`--profile webui`) pre-configured to use Rawi for TTS and STT.
- `.github/workflows/docker.yml`: on PRs, builds the base image and runs the acceptance flow
  (healthy → `rawi pull tiny-voca-ar` → `/v1/audio/speech` wav and mp3), and builds the cohere
  image; on `v*` tags, pushes `linux/amd64` + `linux/arm64` images to GHCR
  (`:X.Y.Z`, `:latest`, `:X.Y.Z-cohere`, `:cohere`).
- CI integration job now also runs on `macos-latest` (native Apple Silicon: real pull, TTS,
  Whisper round trip, server).
- `docs/INSTALL.md`: macOS (Homebrew ffmpeg, `uv tool install` / `pipx` from GitHub, Cohere on
  MPS), Linux, Docker.
- Health probes (`/`, `/health`) are logged at DEBUG instead of INFO.

### Plan changes (M5)
- Rawi is not on PyPI yet, so the macOS docs install from GitHub
  (`uv tool install "rawi @ git+https://github.com/OmarSalah26/RAWI"`); `uv tool install rawi`
  comes with the first PyPI release.
- Compose builds the image locally (`rawi:local`) until the first GHCR release exists.
- The M5 acceptance flow runs in CI (`docker.yml` smoke job and the macOS integration job)
  rather than by hand.

### M4 — Server & model manager
- `ModelManager`: lazy load in a worker thread, per-model lock (concurrent first requests load
  once), `keep_alive` per request or `RAWI_KEEP_ALIVE` (`5m`, `30s`, `0` unloads right away,
  `-1` keeps forever), 15 s reaper, LRU eviction at `RAWI_MAX_LOADED_MODELS` (busy models are
  never evicted), `RAWI_NUM_PARALLEL` concurrent inferences per model (default 1), `ps()`.
- FastAPI server (`rawi serve [--host --port --keep-alive --device]`, default `127.0.0.1:11435`):
  - `POST /v1/audio/speech`: `tts-1`, `tts-1-hd`, `gpt-4o-mini-tts` map to `RAWI_DEFAULT_TTS`;
    OpenAI voices fall back with a warning in `X-Rawi-Warnings`; formats wav, flac, pcm, mp3,
    opus, aac; `"stream": true` sends one chunk per sentence for wav/pcm, and input errors are
    returned as JSON before any audio; every response carries `X-Rawi-Synthetic: true`.
  - `POST /v1/audio/transcriptions`: multipart, `whisper-1` and `gpt-4o(-mini)-transcribe`
    aliases, json/text/verbose_json, language defaults to `ar` (`auto` detects), upload limit
    `RAWI_MAX_UPLOAD_MB` (413).
  - `POST /v1/audio/translations` returns 501; `GET /v1/models` lists pulled models.
  - Native: `POST /api/pull` (NDJSON progress), `GET /api/tags`, `POST /api/show`,
    `DELETE /api/delete`, `GET /api/ps`.
  - OpenAI error shape everywhere (including validation errors as 400), optional bearer key
    (`RAWI_API_KEY`; `/` and `/health` stay public), request log with latency.
- `rawi ps`; `rawi run` sends the request to a running server (reusing the loaded model), or
  runs in-process with `--local` or when no server is up.
- `RawiClient` (httpx) for the CLI.
- Tests: manager lifecycle with a fake clock, routes with fake engines, the official `openai`
  SDK against a live uvicorn server, CLI against the server; slow test: real models behind the
  server, SDK TTS → STT round trip.
- New base dependencies: `fastapi`, `uvicorn`, `python-multipart`; dev: `openai`.

### Plan changes (M4)
- Per-model concurrency uses an `anyio.Semaphore`, not a `CapacityLimiter`: a streaming
  response acquires the slot in the request task and releases it in the body task, which a
  task-bound limiter rejects.
- `rawi run --local` added to skip the server.

### M3 — STT engines
- `audio/io.py`: decode with soundfile, falling back to ffmpeg (415 with a fix if missing);
  ffmpeg preferred for MP3 because libsndfile misreads VBR MP3 length from memory; mono downmix,
  soxr resampling; encode wav, flac, pcm, plus mp3/opus/aac through ffmpeg; streaming WAV header.
- `audio/vad.py`: energy-based trimming of leading/trailing silence; silent input returns an
  empty transcript without running the model.
- `FasterWhisperEngine`: CPU int8 (CTranslate2 has no Metal backend), language passthrough or
  auto-detect, segments with timestamps, faster-whisper's VAD filter on.
- `CohereAsrEngine` (`rawi[cohere]`): lazy torch import, device order CUDA → MPS → CPU with
  fallback after a failed load or smoke inference, BF16 on GPU / FP32 on CPU, long-form via
  `audio_chunk_index`, language check (ar, en).
- `rawi run <stt-model> audio.wav [--language ar|auto] [--format text|json]`.
- `text/metrics.py`: CER with Arabic normalization (tashkeel, alef/ya/ta marbuta).
- Slow tests: TTS → STT round trip (CER < 0.25) for whisper-turbo; Cohere when `HF_TOKEN` and the
  extra are present.
- New base dependencies: `soundfile`, `soxr`, `faster-whisper`.

### Plan changes (M3)
- No committed audio fixtures yet: the round-trip test synthesizes its input with tiny-voca at
  test time (no fixture can drift from the model).
- Cohere loads with transformers' native class (verified), no `trust_remote_code`.

### M2 — TTS engine (tiny-voca-arabic)
- Vendored the tiny-voca-arabic MSA front end and the CATT diacritizer (ONNX) under
  `src/rawi/vendor/` with license headers, `vendor/README.md` (sources, commit SHA, patches) and
  NOTICE entries. Runtime downloads in CATT removed; weights come from `rawi pull`.
- `text/arabic.py`: normalization, sentence splitting, phoneme-budget chunking, detection of
  skipped non-Arabic text.
- Engine interfaces (`engines/base.py`) and a lazy engine factory.
- `TinyVocaEngine` on onnxruntime: sentence chunking, 120 ms silence joins, speed, pitch shift
  (semitones), pitch range, per-sentence streaming, peak limiting, warnings.
- Minimal WAV (PCM16) encoder.
- `rawi run <tts-model> "text" [-o out.wav] [-f file] [--voice] [--speed] [--pitch] [--play] [-y]`,
  with auto-pull after a prompt.
- `RAWI_THREADS` setting (CPU threads per engine, 0 = auto).
- New base dependencies: `numpy`, `onnxruntime`.
- `docs/ARCHITECTURE.md` started (diacritizer decision, phoneme budget).

### Plan changes (M2)
- Sentences split only at `. ! ? ؟ … \n`; commas split only when over budget (as the demo does).
- Budget is `max_tokens - 12` from `onnx/model.json` (500); join silence is 120 ms, not 150 ms.
- WAV encoding moved forward from M3 (needed by `rawi run -o`).

### M1 — Registry & store
- Built-in manifest `registry/models.yaml` with `tiny-voca-ar`, `whisper-turbo`, `whisper-small`,
  `cohere-ar`; revisions pinned to verified commit SHAs (except `whisper-small`, still `main`).
- `ModelSpec` validation, `~/.rawi/models.local.yaml` overrides/extensions, `name:revision`
  references, close-match suggestions for unknown names.
- Local store: idempotent `pull` (Hugging Face `snapshot_download` with `allow_patterns`, plus
  URL assets with sha256 check and zip unpacking), `rawi.json` metadata, `list`, `rm`, `show`.
- Clear errors for gated repos (accept-terms link + `HF_TOKEN`), missing extras, bad checksums.
- CLI: `rawi pull`, `rawi list`, `rawi rm [--yes]`, `rawi show`, `rawi models available`.
- CI job that pulls the real `tiny-voca-ar` model.
- New base dependencies: `pyyaml`, `huggingface_hub`, `httpx`.

### Plan changes (M1)
- Manifest field `extra_assets` became `assets` (url, sha256, unpack, dest, size_mb) because the
  CATT weights live on GitHub releases, not Hugging Face.
- `tiny-voca-ar` pull is ~115 MB, not <30 MB: the CATT diacritizer zip alone is 86 MB.

### M0 — Scaffold
- Python package `rawi` (src layout, hatchling, uv) with extras `cohere`, `dev`, `all`.
- `rawi version` command; Typer CLI with no heavy imports at startup.
- Settings via `RAWI_*` env vars and `~/.rawi/config.toml` (env wins), plus `HF_TOKEN` and `OLLAMA_HOST`.
- Typed errors with fix commands and OpenAI-shaped JSON rendering.
- ruff, mypy, pytest (`slow` marker) and GitHub Actions CI on ubuntu-latest and macos-latest (macos-14 runners are no longer supported).
- LICENSE (Apache-2.0), NOTICE, bilingual README skeleton.

### Plan changes
- Verified model repos (2026-12-03): CATT diacritizer is ONNX-only, so the base install stays
  torch-free; its weights come from GitHub releases (manifest gains a URL asset type in M1);
  tiny-voca's `onnx/model.json` is needed for the phoneme budget. `docs/IMPLEMENTATION_PLAN.md`
  and `docs/PHASES.md` updated.
