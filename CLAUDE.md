# CLAUDE.md — Rawi (راوي)

Rawi is an Ollama-style local runtime for Arabic speech models (TTS + STT) with an OpenAI-compatible API. v1 is pure Python.

## Source of truth
- Read `docs/IMPLEMENTATION_PLAN.md` before doing anything. Implement milestones **in order (M0 → M6, M7 is stretch)**. Don't start a milestone until the previous one's acceptance criteria pass.
- If reality differs from the plan (e.g. a repo's file layout, a model's API), follow reality, update the plan file in the same commit, and note it in `CHANGELOG.md`.

## Commands
- Install dev env: `uv sync --extra dev` (add `--extra cohere` for the Cohere STT engine)
- Run CLI: `uv run rawi --help`
- Tests (fast): `uv run pytest -m "not slow"`
- Tests (real models): `uv run pytest -m slow` (Cohere tests need `HF_TOKEN` + accepted model terms)
- Lint/format: `uv run ruff check . && uv run ruff format .`
- Types: `uv run mypy src/rawi`
- Server: `uv run rawi serve` (default `127.0.0.1:11435`)

## Rules
- Python 3.11, src layout, type hints everywhere.
- Never import torch/transformers/onnxruntime/faster_whisper at module top level outside the engine that needs it. `rawi --help` must stay fast.
- Engines are synchronous and framework-free (numpy in, dataclasses out). The server calls them in a thread.
- Never commit model weights or large audio. Test fixtures < 200 KB.
- Vendored third-party code lives only in `src/rawi/vendor/` with license headers, plus entries in `NOTICE` and `vendor/README.md` (source + commit SHA).
- Error messages must say what went wrong and the exact command to fix it.
- Errors in the API use OpenAI's JSON shape: `{"error": {"message", "type", "code"}}`.
- Synthesized audio responses include the header `X-Rawi-Synthetic: true`.
- Commit after each logical step with a clear message. Keep `CHANGELOG.md` updated per milestone.

## Models (v1)
- TTS: `tiny-voca-ar` → `oddadmix/tiny-voca-arabic` (ONNX, 24 kHz, MSA, max 500 phonemes per call, so split text into sentences)
- STT: `whisper-turbo` (default, ungated, faster-whisper) and `cohere-ar` → `CohereLabs/cohere-transcribe-arabic-07-2026` (gated, needs `rawi[cohere]` and `transformers>=5.4.0`)
