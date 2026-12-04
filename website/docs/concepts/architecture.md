# Architecture

Rawi v1 is pure Python. It is small enough to read in an afternoon; this page is the map.

## Layers

```mermaid
flowchart TB
    subgraph Front ends
        CLI["cli.py<br>rawi run / pull / serve …"]
        SRV["server/<br>FastAPI: /v1 OpenAI, /api Ollama-style"]
    end
    CLI -->|"HTTP, if a server runs"| SRV
    CLI --> F
    SRV --> MGR["manager.py<br>load · keep_alive · LRU · per-model locks"]
    MGR --> F["engines/factory.py<br>engine name → class, imported lazily"]
    F --> TTS["engines/tts/<br>tiny_voca · tiny_voca_cs · supertonic<br>f5 · chatterbox · voxcpm · kokoro<br>xtts · speecht5 · omnivoice · mlx_audio"]
    F --> STT["engines/stt/<br>faster_whisper · qwen3 · cohere"]
    TTS --> V["vendor/<br>tiny-voca front ends · CATT · Supertonic text · dizione"]
    REG["registry/<br>models.yaml + models.local.yaml"] --> F
    STORE["registry/store.py<br>~/.rawi/models/&lt;name&gt;"] --> F
```

| Module | Responsibility |
| --- | --- |
| `registry/manifest.py`, `models.yaml` | Which models exist: repo, pinned revision, files, voices, license. Validated strictly with Pydantic |
| `registry/store.py` | What is downloaded: pulls from Hugging Face (and plain URLs with SHA-256 checks), writes `rawi.json` per model |
| `engines/` | Run a model. Synchronous and framework-free: numpy in, dataclasses out |
| `manager.py` | Owns loaded engines in the server: lazy loading, `keep_alive`, eviction, concurrency |
| `server/` | FastAPI app, OpenAI and Ollama-style routes, error mapping, auth |
| `audio/` | Decode (soundfile, then ffmpeg), resample (soxr), encode wav/flac/pcm/mp3/opus/aac, silence trimming |
| `text/` | Arabic normalization, sentence splitting, budget chunking, CER metric |
| `vendor/` | Third-party front ends, with licenses and source commits |
| `config.py` | Settings from options, `RAWI_*` variables and `config.toml` |
| `errors.py` | Typed errors with a fix command, rendered for the CLI and in OpenAI's shape |

## Design rules

- **Fast startup.** `rawi --help` never imports onnxruntime, CTranslate2, torch or transformers.
  The factory imports an engine module only when a model that uses it is loaded.
- **Engines are synchronous.** No asyncio or FastAPI in engines. The server runs them in worker
  threads, so one engine is easy to test and reuse outside the server.
- **Light base install.** Everything in the base install runs on ONNX Runtime or CTranslate2.
  PyTorch is only pulled in by the optional extras (`qwen`, `cohere`, `f5`, `chatterbox`,
  `voxcpm`, `kokoro`). Extras whose pins clash are declared as uv conflicts.
- **Pinned models.** Every built-in model has an exact commit SHA. Assets from outside Hugging Face
  (the CATT diacritizer) carry a SHA-256 checksum.
- **Helpful errors.** Every error names the fix. The API uses OpenAI's error format.
- **Honest audio.** Synthesized audio is labeled with `X-Rawi-Synthetic: true`.

## Text to speech pipelines

=== "tiny-voca (tiny-voca-ar, -v2, -saudi)"

    ```text
    text → normalize → numbers to words → split into sentences
         → per sentence: CATT diacritization (ONNX) → MSA phonemes
         → split to ≤ 500 phonemes → acoustic model (ONNX) → 24 kHz audio
         → join sentences with 120 ms pauses
    ```

    The diacritizer and the phonemizer are vendored from the model author's Space, because the
    front end must match the one the model was trained with. A fingerprint in `model.json`
    warns at load time if they drift.

=== "Supertonic 3"

    ```text
    text → normalize → numbers to words (Arabic) → chunks of ≤ 300 characters
         → duration predictor → text encoder → vector estimator × steps → vocoder
         → 44.1 kHz audio, chunks joined with 300 ms pauses
    ```

    Text goes in as Unicode characters with a language tag, so there is no diacritizer.

=== "tiny-voca code-switching (tiny-voca-ar-en)"

    ```text
    text → split Arabic and English runs (keeping الـ before English words, and digits
         inside English names) → Arabic: CATT + MSA phonemes · English: dizione phonemes
         → one shared symbol set → acoustic model (ONNX) → 24 kHz audio
    ```

=== "PyTorch engines (F5, Chatterbox, VoxCPM, Kokoro)"

    ```text
    text → normalize → numbers to words → sentences → pieces within the engine's budget
         → model on CUDA / MPS / CPU (fallback if a device fails) → audio per sentence
         → joined with 150 ms pauses, peak-limited
    ```

    | Engine | How it makes the voice |
    | --- | --- |
    | `f5_tts` | Flow matching conditioned on a built-in reference clip and its transcript; Vocos vocoder |
    | `chatterbox` | Speech-token language model + token-to-wave decoder, built-in voice conditionals |
    | `voxcpm` | Voice designed from a text description in parentheses |
    | `kokoro` | StyleTTS 2 from espeak-ng phonemes (after CATT diacritization) and a voice-style tensor |
    | `xtts` | Coqui XTTS v2 GPT + HiFi-GAN decoder from built-in speaker latents |
    | `speecht5` | SpeechT5 encoder-decoder with an x-vector speaker embedding and HiFi-GAN vocoder |
    | `omnivoice` | Voice designed from short tags (`male`, `female`, `deep`, `young`) |
    | `mlx_audio` | mlx-audio models on Apple Silicon, with an optional MSA reference clip |

## Speech to text engines

| Engine | Library | Device | Notes |
| --- | --- | --- | --- |
| `faster_whisper` | CTranslate2 | CPU int8 | VAD filter on, timestamps per segment, language auto-detect |
| `qwen3_asr` | Transformers ≥ 5.13 + torch | CUDA → MPS → CPU | Language forced or detected; ≤ 60 s pieces cut at quiet points |
| `cohere_asr` | Transformers ≥ 5.4 + torch | CUDA → MPS → CPU | BF16 on GPU; falls back if a load or smoke inference fails |

All STT input is decoded, mixed to mono, resampled to 16 kHz, and trimmed of leading and trailing
silence before it reaches the engine.

## The model manager

The server never loads a model at startup. `manager.use(name, keep_alive)` is an async context
manager that:

1. Loads the engine in a worker thread if needed, under a per-model lock, so concurrent first
   requests load it once.
2. Makes room first if `RAWI_MAX_LOADED_MODELS` would be exceeded, unloading the least recently
   used idle model.
3. Limits concurrent inferences per model with a semaphore (`RAWI_NUM_PARALLEL`).
4. Sets the expiry from `keep_alive` when the request ends. A background reaper unloads expired
   models every 15 seconds.

## Packaging

- **Python package** built with hatchling; the `rawi` command is a Typer app.
- **Docker**: multi-stage image on `python:3.11-slim`, locked with `uv sync --frozen`, ffmpeg
  included, non-root user, `/data` volume, health check. A `cohere` target adds CPU PyTorch.
- **CI** (GitHub Actions): lint, types and fast tests on Ubuntu and macOS (Apple Silicon); real
  model tests; a Docker smoke test that pulls a model and calls the API.
