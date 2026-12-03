# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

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
