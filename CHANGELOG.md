# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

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
