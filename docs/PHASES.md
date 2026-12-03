# Rawi v1: Implementation Phases

This turns milestones M0 to M7 from the implementation plan into phases with ordered tasks, dependencies, deliverables, acceptance checks and things to verify first. It refines the earlier PHASES.md and folds in facts checked against Hugging Face and PyPI on 2026-12-03. The implementation plan stays the source of truth; where reality differs, the plan gets updated in the same commit.

**Gate after every phase:** `uv run pytest -m "not slow"`, `ruff check`, `ruff format --check`, `mypy src/rawi`, a CHANGELOG entry, and the phase's own acceptance checks. The next phase does not start until all pass.

## What I verified before planning

| Item | Finding | Effect on the plan |
|---|---|---|
| `oddadmix/tiny-voca-arabic` files | `onnx/model.onnx`, `onnx/model.json`, `config.json`, `model.safetensors`, `tiny-voca-arabic.pt`, `code/*.py`, `samples/*.wav`. Commit `a0123ed`. Apache-2.0, ungated | `allow_patterns` = `onnx/model.onnx`, `onnx/model.json`, `config.json`. Plan omitted `model.json`, which holds `sample_rate` and `max_tokens` |
| Demo Space `oddadmix/tiny-voca-arabic` | Contains `app.py`, `tiny_voca_ar/` (frontend, numbers, text), `catt_tashkeel/` (Apache-2.0). Commit `64e3e2a` | Vendor source and SHA are now known |
| CATT runtime deps | Space `requirements.txt` is only `onnxruntime`, `numpy`, `tqdm`. CATT runs on ONNX | **The biggest risk is gone: base install stays torch-free, no optional tashkeel extra needed** |
| CATT weights | Not on Hugging Face. Downloaded at first use from GitHub releases `abjadai/catt` v2 (`ed_model_onnx.zip`), extracted into the package folder | Manifest needs a URL asset type (url + sha256 + unzip). The vendored downloader must be patched to write under `RAWI_HOME` and be fetched by `rawi pull`, not at runtime |
| Demo chunking | Uses `max_tokens - 12` from `model.json`, 120 ms gaps, splits at sentence end, then commas, then word halves, peak-normalizes to 0.99 | Use `model.json` for the phoneme budget instead of a hardcoded 480; match the demo's join and normalize behavior |
| `CohereLabs/cohere-transcribe-arabic-07-2026` | Gated "auto" (approved on accept), ~4.1 GB BF16, commit `c3e911b`. Ships `modeling_cohere_asr.py` and other custom code files | Verify in M3 whether transformers 5.4+ loads it natively or needs `trust_remote_code=True` |
| `deepdml/faster-whisper-large-v3-turbo-ct2` | `model.bin`, `config.json`, `tokenizer.json`, `vocabulary.json`, `preprocessor_config.json`. Commit `4df90f7`. **MIT** licence | Add to NOTICE; manifest should show MIT, not Apache |
| Name `rawi` | PyPI name free. HF org `rawi-ai` not found (appears free). GitHub org could not be checked from here | Recheck GitHub and register names before first public push |

## Phase 0: Prerequisites

**Depends on:** nothing. **Needs from omar:** a GitHub repo added to this project.

1. Install `uv` and `ffmpeg` (`brew install uv ffmpeg`), `uv python install 3.11`.
2. Create the repo, branch `main`, commit `CLAUDE.md`, `docs/IMPLEMENTATION_PLAN.md`, this phases file, `.gitignore`.
3. Decide where long runs go (CI vs local).

**Deliverables:** repo with docs. **Accept:** `uv --version` and `ffmpeg -version` work; first commit pushed.

## M0: Scaffold (about half a day)

**Depends on:** Phase 0.

1. `pyproject.toml` (hatchling, src layout, Python >=3.10, `.python-version` 3.11), extras `cohere`, `dev`, `all`; entry point `rawi = "rawi.cli:app"`; `__init__.py` with `__version__`, `__main__.py`.
2. `config.py` with pydantic-settings for all `RAWI_*` vars plus `HF_TOKEN`, `OLLAMA_HOST`; env overrides `~/.rawi/config.toml`. Rich logging.
3. `errors.py`: `RawiError` with message, fix command, HTTP status, OpenAI type and code; subclasses for not found, not pulled, missing extra, gated, bad audio, ffmpeg required.
4. `cli.py` with `version`, no heavy top-level imports.
5. ruff, mypy, pytest (`slow` marker) config; CI on ubuntu-latest and macos-latest (Apple Silicon; the macos-14 runner is no longer supported).
6. LICENSE, NOTICE stub, README skeleton (EN + AR), CHANGELOG.

**Deliverables:** installable package, CI workflow. **Accept:** `uv run rawi version` prints the version; a test proves `rawi --help` imports no torch, onnxruntime, faster_whisper or transformers; CI green.

## M1: Registry and store (about 1 day)

**Depends on:** M0.

1. Write the verified file lists and commit SHAs above into `models.yaml`; pin `revision`.
2. Extend `ModelSpec` with an asset type for non-HF downloads: `{url, sha256, unpack: zip, dest}`. Needed for CATT.
3. `manifest.py`: load built-in plus `~/.rawi/models.local.yaml`, `name[:revision]` parsing, difflib suggestions, `default_tts`, `default_stt`.
4. `store.py`: idempotent pull via `snapshot_download` plus URL assets with checksum check; write `rawi.json`; `list`, `rm`, `show`; 401/403 becomes a gated error with the accept-terms link.
5. CLI `pull` (Rich progress), `list`, `rm [--yes]`, `show`, `models available`.

**Deliverables:** working model store and CLI. **Accept:** real `rawi pull tiny-voca-ar` downloads about 115 MB including CATT weights (the zip is 86 MB, so the original 30 MB target was not realistic); `list` shows it; `rm` removes it; unit tests mock all downloads.

**Verified:** `ed_model_onnx.zip` is 85.9 MB, sha256 `75d2a636…b3ce`, holding `encoder.onnx` (40 MB) and `decoder.onnx` (53 MB).

## M2: TTS engine, tiny-voca-arabic (1 to 2 days)

**Depends on:** M1 (needs pulled model plus CATT assets).

1. Vendor `tiny_voca_ar/` and `catt_tashkeel/` from Space commit `64e3e2a` into `src/rawi/vendor/`, with headers, `vendor/README.md` and NOTICE entries (tiny-voca by n4ze3m, tiny-voca-arabic, CATT by abjadai).
2. Patch CATT: take model paths from the store, remove the runtime download and `tqdm`/print output. Record the patch in `vendor/README.md`.
3. `text/arabic.py`: normalization, sentence split, phoneme-budget chunking using `max_tokens - 12` from `model.json`, non-Arabic warning detection.
4. `engines/base.py` and `engines/factory.py` with lazy imports.
5. Minimal WAV PCM16 encoder (moved up from M3, `run -o` needs it).
6. `TinyVocaEngine`: CPU session, configurable threads (also `CATT_THREADS`), chunked synthesis, silence joins, peak normalize, speed and pitch options, per-sentence stream.
7. CLI `rawi run <tts> "text" [-o] [-f] [--speed] [--play]`, auto-pull with prompt.

**Deliverables:** Arabic text to WAV from the CLI. **Accept:** valid 24 kHz WAV; a 3-paragraph text over 500 phonemes works; text unit tests plus slow test (duration over 0.5 s, no NaNs).

**Verify first:** whether the model card's `code/` and the Space's `tiny_voca_ar/` are identical (vendor one copy only).

## M3: STT engines (about 2 days)

**Depends on:** M2 (round-trip test uses TTS output as fixtures).

1. Full `audio/io.py`: soundfile, then ffmpeg fallback, then a 415 error; mono downmix, soxr resample; encode wav, flac, pcm, and mp3/opus/aac when ffmpeg exists.
2. `audio/vad.py`: energy-based trim of leading and trailing silence.
3. `FasterWhisperEngine`: CPU int8, language passthrough, segments with timestamps.
4. `CohereAsrEngine`: lazy torch import, missing-extra error, device `auto → mps → cpu` with fallback after a failed smoke inference, long-form via `audio_chunk_index`.
5. CLI `run` dispatches on model task; STT options `--language`, `--format`.
6. Fixtures generated with tiny-voca (under 200 KB each); CER helper with Arabic normalization.

**Deliverables:** transcription from the CLI with two engines. **Accept:** TTS to STT round trip CER under 0.25 for `whisper-turbo`, and for `cohere-ar` when token and extra are present; clear errors when either is missing.

**Verify first:** whether `CohereAsrForConditionalGeneration` ships in transformers 5.4+ or needs `trust_remote_code`; whether MPS supports the model's ops. **Needs from omar:** `HF_TOKEN` with Cohere terms accepted (only for the Cohere path).

## M4: Server and model manager (about 2 days)

**Depends on:** M2 and M3 (engines), though the manager and routes are built and tested against fake engines.

1. `manager.py`: per-model lock, `keep_alive` (5m, -1, 0), 15 s reaper, LRU with `max_loaded_models`, one inference at a time per model, `ps()`.
2. `server/app.py`: lifespan, OpenAI-shape errors, optional API key, request logging, `/health`, `/`.
3. OpenAI routes: `/v1/audio/speech` (tts-1 aliases, unknown voice falls back, formats, streaming, `X-Rawi-Synthetic`, `X-Rawi-Warnings`), `/v1/audio/transcriptions` (whisper-1 alias, json/text/verbose_json, upload limit), `/v1/audio/translations` returns 501, `/v1/models`.
4. Native routes: `/api/pull` (NDJSON), `/api/tags`, `/api/show`, `/api/delete`, `/api/ps`.
5. `client.py`; CLI `serve`, `ps`; `run` uses the server when reachable.
6. Compatibility tests with the official `openai` SDK.

**Deliverables:** OpenAI-compatible local server. **Accept:** both SDK calls work; second request has no load delay; model unloads after keep_alive.

**Status:** done (see CHANGELOG, M4).

## M5: Packaging, Docker and macOS (about 1 day)

**Depends on:** M4.

1. Dockerfile (python:3.11-slim, ffmpeg, non-root, `/data` as `RAWI_HOME`, healthcheck, port 11435); second target `cohere` with CPU torch wheels.
2. `docker-compose.yml` with volume, optional `HF_TOKEN`, Open WebUI example.
3. GitHub Action for multi-arch images to GHCR on tags.
4. macOS install docs (`uv tool install`, `pipx`, `brew install ffmpeg`); verify MPS path for Cohere.

**Deliverables:** images and install docs. **Accept:** `docker compose up`, `/health` ok, pull then `/v1/audio/speech` returns audio; same flow natively on the Mac.

**Verify first:** the image must allow outbound access to GitHub releases (CATT weights), not only Hugging Face.

**Status:** done (see CHANGELOG, M5).

## M6: Hub, docs and community (1 to 2 days)

**Depends on:** M5.

1. `docs/API.md`, `docs/MODELS.md`, `docs/ARCHITECTURE.md` (record the "CATT is ONNX, base stays torch-free" decision).
2. `hub/` static site from `models.yaml` (RTL-aware, AR + EN), GitHub Pages.
3. `scripts/bench.py` (RTF and peak RSS per model to JSON for the hub).
4. README: 3-command quick start, Open WebUI setup, synthetic-voice disclosure.
5. Name check and HF org README draft.

**Deliverables:** docs and live model hub. **Accept:** a dry run of adding a model using only `MODELS.md` succeeds. **Needs from omar:** creating the PyPI project and HF org.

**Status:** done (see CHANGELOG, M6). Owner steps left: enable GitHub Pages, create the Hugging Face org.

## M7: Stretch, Ollama voice pipeline (1 to 2 days, only after M0 to M6)

**Depends on:** M6.

1. `integrations/ollama.py` calling `/api/chat`.
2. `rawi chat --stt --llm --tts` push-to-talk with `sounddevice` (extra `rawi[mic]`).
3. `POST /api/voice` (audio in, audio out).

**Accept:** a spoken Arabic question gets a spoken Arabic answer on a Mac.

**Verify first:** which Arabic LLMs are actually available in Ollama at that time.

## Changes from the original plan

- CATT needs no torch, so the "optional diacritizer" branch in M2 and the matching risk row are dropped.
- CATT weights come from GitHub releases, so the manifest gains a URL asset type (M1).
- Phoneme budget comes from `onnx/model.json` instead of a hardcoded 480.
- Minimal WAV encoding moves from M3 to M2; `bench.py` lands in M6.
- faster-whisper turbo is MIT, not Apache; NOTICE and manifest reflect that.

## What only omar can provide

- A GitHub repo added to this project (needed before Phase 0).
- `HF_TOKEN` with Cohere terms accepted (M3 and M5 Cohere paths only).
- PyPI and HF org accounts (M6).
