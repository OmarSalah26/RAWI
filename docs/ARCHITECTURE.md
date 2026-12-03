# Rawi architecture

This file records design decisions as they are made. The full design is in
[IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) §4.

## Layers

```
cli.py ─┐                       ┌─ registry/ (manifest + local store)
        ├─ engines/factory.py ──┤
server/ ┘   (lazy imports)      └─ engines/{tts,stt}/*  ── vendor/ (third-party front ends)
```

- **Registry** (`registry/manifest.py`, `models.yaml`): which models exist. **Store**
  (`registry/store.py`): what is downloaded under `RAWI_HOME/models/<name>/`.
- **Engines** are synchronous and framework-free (numpy in, dataclasses out). The factory imports
  an engine module only when a model of that engine is used, so `rawi --help` never loads
  onnxruntime, torch or CTranslate2.

## TTS: tiny-voca-arabic (M2)

Pipeline: `normalize` → numbers to words → split into sentences → per sentence: CATT
diacritization → rule-based MSA phonemes → ONNX acoustic model → join with 120 ms silences.

### Decision: the diacritizer stays in the base install (no torch)

The plan anticipated that the CATT diacritizer might need torch, which would have forced an
optional `rawi[tashkeel]` extra and a "pre-diacritized input only" fallback. Inspection of the
tiny-voca-arabic Space (2026-12-03) showed CATT runs on **onnxruntime only** (encoder + decoder
ONNX, ~93 MB, downloaded from GitHub release `abjadai/catt` v2). So:

- CATT is always on; manual tashkeel in the input is still respected by the model.
- Base install dependencies stay light: `onnxruntime`, `numpy`. No torch.
- CATT weights are a manifest `assets` entry fetched by `rawi pull`, never at runtime.

### Phoneme budget

`onnx/model.json` declares `max_tokens: 512`; like the reference demo we keep a 12-token margin
(budget 500). A sentence over budget is split at clause punctuation, then into halves between
words, recursively. A single word over budget is skipped with a warning.

### Front-end fidelity

The vendored front end must be the one the model was trained with. `model.json` carries a
`frontend_fingerprint`; the engine logs a warning at load if the vendored front end's fingerprint
differs, and a unit test pins the expected value.

## STT engines (M3)

- **faster-whisper** runs on the CPU with int8 (CTranslate2 has no Metal backend; int8 is fast on
  Apple Silicon). Faster-whisper's VAD filter is on; fully silent input returns an empty transcript
  without running the model.
- **Cohere** (`rawi[cohere]`) uses transformers' native `CohereAsrForConditionalGeneration` (no
  `trust_remote_code`). Device order: CUDA, then MPS, then CPU; a failed load or smoke inference on
  a GPU falls back to the next device. BF16 on GPU, FP32 on CPU.
- Audio input goes through `audio/io.py`: soundfile first, ffmpeg as the fallback (and always for
  MP3, whose VBR length libsndfile misreads from memory), then mono and soxr resampling.

## Server and model manager (M4)

```
HTTP ─▶ FastAPI routes ─▶ ModelManager.use(name, keep_alive) ─▶ engine (in a worker thread)
          (/v1, /api)        │ per-model lock: concurrent first requests load once
                             │ semaphore: RAWI_NUM_PARALLEL inferences per model
                             │ LRU eviction at RAWI_MAX_LOADED_MODELS (never a busy model)
                             └ reaper task (15 s) unloads models past keep_alive
```

- Engines stay synchronous; the server calls them with `anyio.to_thread`. Streaming speech
  generates one sentence per chunk in the thread pool, and input errors surface as JSON before the
  200 status is sent.
- The per-model concurrency limit is an `anyio.Semaphore`, not a `CapacityLimiter`: a streaming
  response acquires it in the request task and releases it in the response-body task.
- `rawi run` asks a running server first (`/health`), so a model the server already holds is not
  loaded twice; `--local` runs in-process.
- Errors are `RawiError` subclasses (status, OpenAI `type` and `code`, and a fix command), rendered
  the same way by the CLI and the API.

## Packaging (M5)

The Docker image installs the locked environment with uv in a build stage and copies only the
virtualenv into a `python:3.11-slim` runtime with ffmpeg. Models live in the `/data` volume. The
`cohere` target installs PyTorch's CPU wheel at the locked version and drops torch's CUDA-only
dependencies, which `uv export` would otherwise include.

## Model hub (M6)

`hub/build.py` renders the built-in manifest into a static bilingual page and `models.json`,
deployed to GitHub Pages by `.github/workflows/hub.yml`. The manifest stays the single source of
truth for the CLI, the API and the hub.
