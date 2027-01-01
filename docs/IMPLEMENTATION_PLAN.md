# Rawi (راوي) — v1 Implementation Plan

> Ollama-style local runtime for **Arabic speech models** (TTS + STT).
> v1 is pure Python. This document is the source of truth for Claude Code. Work milestone by milestone; do not start a milestone until the previous one's acceptance criteria pass.

---

## 0. Product summary

**One sentence:** `rawi pull` an Arabic speech model, `rawi run` it from the terminal, or `rawi serve` an OpenAI‑compatible API that any app (Open WebUI, OpenAI SDKs, voice agents) can call — fully local, no audio leaves the machine.

**v1 goals**
- Python package + CLI named `rawi`.
- One TTS model: `oddadmix/tiny-voca-arabic` (ONNX, CPU).
- STT: `CohereLabs/cohere-transcribe-arabic-07-2026` (best Arabic accuracy) plus a lightweight, ungated fallback engine via faster-whisper.
- Commands: `pull`, `run`, `list`, `rm`, `show`, `ps`, `serve`, `version`.
- OpenAI‑compatible endpoints: `/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/models`.
- Runs on **macOS (Apple Silicon)** natively and in **Docker** (linux/amd64 + linux/arm64, CPU).
- Model registry as a YAML manifest in the repo (later mirrored as a Hugging Face org + simple website).

**Explicit non‑goals for v1** (do NOT build): voice cloning, realtime WebSocket/WebRTC API, GPU/CUDA images, Windows, GUI, C++/GGML engines, multi-node, auth beyond an optional API key, model training/fine-tuning.

---

## 1. Model facts (verified from model cards — respect these)

### 1.1 TTS — `oddadmix/tiny-voca-arabic`
- MSA only, one synthetic voice `a000` (voice id `0`). ~4.5M params, ~21 MB ONNX. Apache‑2.0.
- Files (verified 2026-12-03, commit `a0123ed`): `onnx/model.onnx`, `onnx/model.json` (holds `sample_rate`, `max_tokens`), `config.json`, `model.safetensors`, PyTorch `tiny-voca-arabic.pt`, Arabic front-end code in `code/`, `samples/*.wav`. The **full front end (incl. CATT diacritizer)** lives in the demo Space `oddadmix/tiny-voca-arabic` (commit `64e3e2a`): `app.py`, `tiny_voca_ar/`, `catt_tashkeel/` (Apache-2.0). Vendor what is needed (see M2).
- CATT is **ONNX-only** (Space deps: `onnxruntime`, `numpy`, `tqdm`), so the base install stays torch-free. Its weights are not on Hugging Face: they come from GitHub releases `abjadai/catt` v2 (`ed_model_onnx.zip`, encoder + decoder ONNX). The manifest needs a URL asset type for them (M1).
- Pipeline: `expand_numbers` → CATT diacritization (automatic; manual tashkeel allowed) → rule-based phonemizer (49 symbols) → acoustic model + source-filter synth (no vocoder).
- Input: Latin script, emoji, symbols (except digits and `%`) are skipped. **Max 500 phonemes per call (~32 s)** → must split long text into sentences.
- Output: **24 kHz mono float32** numpy array.
- ONNX inputs: `tokens` int64 `[1,N]`, `stress` int64 `[1,N]`, `voice` int64 `[1]`, `speed` f32 `[1]` (1.0 = natural, higher = faster), `pitch_shift` f32 `[1]` (+0.058 ≈ 1 semitone), `pitch_range` f32 `[1]`. Outputs: `audio, durations`.
- Reference usage:
  ```python
  session = ort.InferenceSession(".../onnx/model.onnx", providers=["CPUExecutionProvider"])
  phones = phonemize(expand_numbers(text))
  one = lambda v: np.array([v], dtype=np.float32)
  audio, durations = session.run(None, {
      "tokens": np.array([phones.ids], dtype=np.int64),
      "stress": np.array([phones.stress], dtype=np.int64),
      "voice": np.array([0], dtype=np.int64),
      "speed": one(1.0), "pitch_shift": one(0.0), "pitch_range": one(1.0)})
  ```
- Author requests that listeners be told audio is synthetic → add `X-Rawi-Synthetic: true` response header and mention in README.

### 1.1b TTS (second engine) — `Supertone/supertonic-3` (added 2026-12-03 from the Open TTS Leaderboard)
- ONNX, CPU, ~400 MB, 44.1 kHz. Four graphs: `duration_predictor`, `text_encoder`, `vector_estimator` (flow matching, run `steps` times, SDK default 8), `vocoder`; config `onnx/tts.json`, char ids from `onnx/unicode_indexer.json`.
- Text is raw Unicode (NFKD) wrapped in `<lang>…</lang>`: no phonemizer or diacritizer. Reference chunks text at 300 chars and joins chunks with 0.3 s silence; default speed 1.05.
- Voices: 10 preset style JSONs (`voice_styles/M1..M5, F1..F5`). Custom styles come from Supertone's paid Voice Builder (reference-audio cloning), which stays a non-goal.
- License: model OpenRAIL-M; reference code MIT (front end vendored in `src/rawi/vendor/supertonic/`).

### 1.1c TTS — more tiny-voca checkpoints (added 2026-12-03 from a wider Hub search)
- `oddadmix/tiny-voca-arabic-v2.1` (`tiny-voca-ar-v2`): same ONNX layout and front-end fingerprint as v1, eight speakers (voice ids 0-7).
- `Messam174/tiny-voca-arabic-TTS-saudi` (`tiny-voca-saudi`): Saudi fine-tune, same layout. The author's ONNX path reads text "colloquially" (drops the optional case endings the front end marks in `Phonemized.optional`); Rawi exposes that as the `case_endings` option, set to false for this model via the new manifest `options` field.
- `oddadmix/tiny-voca-arabic-code-switching` (`tiny-voca-ar-en`, added 2026-12-04): MSA with English words mixed in, voices `arcs_male`/`arcs_female`. Same ONNX inputs/outputs, but a different front end (86 symbols, fingerprint `5d58edec…`): English runs go through dizione (CMUdict lexicon + NumPy G2P, data in the repo's `phonemizer/`), and `الـ` before an English word is the Arabic article. So it gets its own engine, `tiny_voca_cs_onnx`, a subclass of the tiny-voca engine; the MSA rules and number reading are reused from `vendor/tiny_voca_ar/` (identical code). `scripts/vendor_tiny_voca_cs.py` re-vendors the front end at a pinned commit.
- Skipped for now: tiny-voca distilled sizes (micro/nano/...), Kokoro/StyleTTS2 ONNX models (need espeak-ng, GPL), Piper/VITS dialect voices (need a new engine), cloning-based or non-commercial models.

### 1.1d TTS — Arabic TTS Arena models (added 2026-12-04 from huggingface.co/spaces/Navid-AI/Arabic-TTS-Arena)
- The Arena's `leaderboard.json` lists 31 models. Closed/API-only (not addable): Coda-V2, AIC TTS v1, Gemini 3.1 Flash TTS, Audar-TTS-V1-Pro, Grok Voice TTS, SILMA TTS v2 MSA, Hamsa TTS, SILMA TTS v1 Large. Already in Rawi: Supertonic 3.
- Permissive open weights added on four new PyTorch engines, each behind its own extra (they pin clashing torch/transformers versions, declared as `[tool.uv] conflicts`):
  - `chatterbox` (`rawi[chatterbox]`): `ResembleAI/chatterbox` Multilingual V3 (`chatterbox-ar`), `oddadmix/lahgtna-chatterbox-v1`/`-v0` (`lahgtna`, `lahgtna-v0`), MIT. PyPI `chatterbox-tts` 0.1.7 hardcodes the V2 T3 file, so the engine assembles the model itself with `options.t3_file`.
  - `voxcpm` (`rawi[voxcpm]`): `openbmb/VoxCPM2` (`voxcpm2`), Apache-2.0, 48 kHz. Voices are voice-design prompts; denoiser and torch.compile off.
  - `masry_speech` (same `voxcpm` extra, added 2027-01-01): `MLOpsMENA/Masry-Speech` (`masry-speech`), Apache-2.0, gated (automatic approval). A 72 MB LoRA on VoxCPM 2 for Egyptian Arabic with English words; the new manifest field `base_model` makes `rawi pull` fetch `voxcpm2` once and share it. Text goes through the repo's own `text_normalizer.py` (pulled at the pinned commit) before Rawi's MSA number reading.
  - `f5_tts` (`rawi[f5]`): `silma-ai/silma-tts` (`silma-tts`, Apache-2.0, own 150M arch, CATT tashkeel) and the Apache-2.0 Habibi specialized models (`habibi-msa/-egy/-irq/-mar/-alg`; SAU, UAE and Unified are CC-BY-NC-SA). Reference clips and the Vocos vocoder are manifest assets; sampling follows Habibi's `infer_batch_process` (dialect tag `<id>〈text〉`).
  - `kokoro` (`rawi[kokoro]`): `oddadmix/Nabra-82M-v0.1` (`nabra`), Apache-2.0. Front end from the model card's `arabic_g2p.py`, with CATT in place of camel-tools.
- Non-commercial open weights (second change, 2026-12-04; omar asked for these too, each flagged by its license):
  - `f5_tts`: Habibi `habibi` (Unified; voices msa/najdi/uae/egy/irq/mar/alg pick dialect + reference clip through per-voice options `ref_audio:<voice>`), `habibi-sau` (Najdi/Hijazi/Gulf voices), `habibi-uae` (CC-BY-NC-SA); `IbrahimSalah/Arabic-F5-TTS-v2` (`arabic-f5`, new arch `f5_base_arabic`: 18 heads, 8 conv layers, `pe_attn_head` 1; CATT tashkeel, cfg 1.8).
  - New `xtts` engine (`rawi[xtts]`, coqui-tts MPL-2.0): `coqui/XTTS-v2` (`xtts-v2`, built-in speakers) and `NightPrince/Fasih-TTS-V1` (`fasih`, `speaker_latents.pt`, CATT tashkeel), CPML.
  - New `speecht5` engine (`rawi[speecht5]`): `MBZUAI/speecht5_tts_clartts_ar` (`speecht5-ar`, CC-BY-NC-4.0) + `microsoft/speecht5_hifigan` and the `herwoww/arabic_xvector_embeddings` parquet (row 105) as assets.
  - New `omnivoice` engine (`rawi[omnivoice]`): `k2-fsa/OmniVoice` (CC-BY-NC weights), voice-design tag lists as voices.
  - New `mlx_audio` engine (`rawi[mlx]`, Apple Silicon only; Voxtral and Higgs have no CPU/torch path): `voxtral-tts` (4-bit conversion, voice `ar_male`), `higgs-tts-3`, `fish-s2-pro` (the last two speak in the voice of the Habibi MSA reference clip).
- Still skipped: Fish Speech S1-mini (gated, older dual-AR arch), KaniTTS (needs NeMo, LFM license), Arabic Spark (custom code; mlx-audio's Spark support for it is unverified), OuteTTS (mlx-audio picks it by repo name and fetches the DAC codec at runtime), MOSS-TTS 8B (too large for the value), MOSS-TTS-Nano (added, then removed: its first real CI run on an M-series Mac produced no recognizable Arabic, CER 0.8).

### 1.2 STT (primary) — `CohereLabs/cohere-transcribe-arabic-07-2026`
- 2B params, BF16, Conformer encoder-decoder. Apache‑2.0. **Gated** on Hugging Face → user must accept terms and provide `HF_TOKEN`.
- Requires `transformers>=5.4.0`, `torch`, `soundfile`, `librosa`, `sentencepiece`, `protobuf`, `accelerate`. Verified 2026-12-03: transformers ships `CohereAsrForConditionalGeneration` natively (`models/cohere_asr`), so no `trust_remote_code`; the repo's own `modeling_*.py` files are not used. Gate type is "auto" (access granted on accepting the terms).
- Usage:
  ```python
  processor = AutoProcessor.from_pretrained(MODEL_ID)
  model = CohereAsrForConditionalGeneration.from_pretrained(MODEL_ID, device_map="auto")
  audio = load_audio(path, sampling_rate=16000)
  inputs = processor(audio, sampling_rate=16000, return_tensors="pt", language="ar")
  inputs.to(model.device, dtype=model.dtype)
  out = model.generate(**inputs, max_new_tokens=256)
  text = processor.decode(out, skip_special_tokens=True)
  ```
- Long audio: processor chunks automatically; keep `audio_chunk_index = inputs.get("audio_chunk_index")` and pass to `processor.decode(..., audio_chunk_index=..., language="ar")`, take `[0]`.
- Limits: no language auto-detect (pass `language`, default `"ar"`; `"en"` supported), no timestamps, no diarization, hallucinates on silence/noise → **put Silero VAD (or energy gate) in front** (M3 stretch; at minimum trim leading/trailing silence).
- Apple Silicon: no official guidance. Try `mps` with `PYTORCH_ENABLE_MPS_FALLBACK=1`; fall back to CPU automatically if load or a smoke inference fails. Make device configurable (`auto|cpu|mps`).

### 1.2b STT — `Qwen/Qwen3-ASR-1.7B-hf` (added 2026-12-03 from the Arabic ASR leaderboard, avg WER 33.36)
- transformers-native since 5.13 (`AutoModelForMultimodalLM`, `processor.apply_transcription_request(audio, language=...)`, `processor.decode(..., return_format="parsed")`). Optional extra `rawi[qwen]`.
- Language: forced by prefilling `language <Name><asr_text>`, or auto-detected when `None`. Apache-2.0, ungated, ~4.1 GB.
- The feature extractor does not truncate at 30 s, but Rawi still cuts audio into ≤60 s pieces at quiet points to bound memory. No timestamps (that needs Qwen3-ForcedAligner, which has no Arabic).

### 1.3 STT (fallback, ungated) — faster-whisper
- Engine: `faster-whisper` (CTranslate2), CPU int8 on Mac/Docker.
- Default model: `deepdml/faster-whisper-large-v3-turbo-ct2` (alias `whisper-turbo`). Also register `Systran/faster-whisper-small` (alias `whisper-small`) for low-RAM machines. Added from the Open Universal Arabic ASR Leaderboard (2026-12-03): `Systran/faster-whisper-large-v3` (`whisper-large-v3`, avg WER 36.9 vs 40.1 for turbo) and `Systran/faster-whisper-medium` (`whisper-medium`). From the wider Hub search: `SohailElsek/whisper-large-v3-arabic-dialectal-v2-ct2` (`whisper-dialectal`, 13 Arabic dialects).
- Purpose: works out of the box without an HF token; proves the multi-engine design.

### 1.3b STT — `TelegramMessenger/TinyASR` (`tinyasr-ar`, added 2026-12-31)
- INT4 Zipformer, 30 MB, Apache-2.0, ungated, CPU only. Published FLEURS Arabic WER 5.0 (CER 2.0), Common Voice 17 WER 6.2 (CER 1.8).
- The library is Rust/C with no official Python package (the `tinyasr` package on PyPI is third-party, GPL-3.0 and needs Python 3.12+). Rawi runs the author's WebAssembly build in-process with `wasmtime` (core dependency): same C API, no compiler. The `.wasm` comes from the GitHub repo, pinned by commit and SHA-256.
- One language per call, no detection: `ar` or a dialect code (`ar-EG`, `ar-Gulf`, `ar-MA`...). Own VAD and long-audio windowing; word times. Arabic only: English words mostly come out in Arabic letters. Single-threaded.

---

## 2. Tech stack

| Concern | Choice |
|---|---|
| Python | 3.11 (min 3.10, required by transformers 5.x) |
| Packaging | `uv` + `pyproject.toml` (hatchling), src layout |
| CLI | Typer + Rich (progress bars, tables) |
| Server | FastAPI + Uvicorn |
| Config | pydantic-settings (env vars `RAWI_*` + `~/.rawi/config.toml`) |
| Downloads | `huggingface_hub` (`snapshot_download`, respects `HF_TOKEN`) |
| TTS runtime | `onnxruntime` |
| STT runtime | `transformers` + `torch` (extra `rawi[cohere]`), `faster-whisper` (core) |
| Audio I/O | `numpy`, `soundfile`, `soxr` (resampling); `ffmpeg` binary optional for mp3/m4a/ogg decode + mp3 encode |
| HTTP client | `httpx` (CLI→server, Ollama bridge) |
| Quality | `ruff` (lint+format), `mypy` (strict on `src/rawi/core`), `pytest`, `pytest-asyncio` |

**Dependency extras** (keep base install light):
- `rawi` (base): CLI, server, tiny-voca TTS, faster-whisper STT.
- `rawi[cohere]`: torch + transformers>=5.4 + librosa + sentencepiece + protobuf + accelerate.
- `rawi[qwen]`, `rawi[chatterbox]`, `rawi[voxcpm]`, `rawi[f5]`, `rawi[kokoro]`, `rawi[xtts]`, `rawi[speecht5]`, `rawi[omnivoice]`: one per torch engine (§1.1d). `rawi[mlx]`: mlx-audio, Apple Silicon only.
- `rawi[dev]`: test/lint tools.
- `rawi[all]`.

If a user pulls/runs `cohere-ar` without the extra installed, fail with a clear message: `pip install "rawi-speech[cohere]"`.

---

## 3. Repository layout

```
rawi/
├── pyproject.toml
├── README.md                # English + Arabic sections
├── LICENSE                  # Apache-2.0
├── NOTICE                   # attributions: tiny-voca, tiny-voca-arabic, CATT, Cohere, faster-whisper
├── CLAUDE.md
├── docs/
│   ├── IMPLEMENTATION_PLAN.md
│   ├── API.md
│   ├── MODELS.md            # how to add a model (community guide)
│   └── ARCHITECTURE.md
├── src/rawi/
│   ├── __init__.py          # __version__
│   ├── __main__.py          # python -m rawi
│   ├── cli.py               # Typer app
│   ├── config.py            # Settings
│   ├── errors.py            # typed exceptions → HTTP/CLI errors
│   ├── registry/
│   │   ├── models.yaml      # built-in manifest
│   │   ├── manifest.py      # pydantic ModelSpec, load/validate
│   │   └── store.py         # local model store: pull, list, rm, paths, metadata
│   ├── engines/
│   │   ├── base.py          # TTSEngine / STTEngine ABCs, result dataclasses
│   │   ├── factory.py       # engine name → class (lazy import)
│   │   ├── tts/tiny_voca.py
│   │   └── stt/{cohere.py, faster_whisper.py}
│   ├── manager.py           # ModelManager: lazy load, keep_alive, LRU, locks
│   ├── audio/
│   │   ├── io.py            # decode(bytes)->(np.float32 mono, sr); encode(arr, sr, fmt)->bytes
│   │   └── vad.py           # silence trim (energy) ; Silero later
│   ├── text/arabic.py       # normalization, sentence splitting, phoneme-budget chunking
│   ├── server/
│   │   ├── app.py           # create_app(), lifespan starts manager reaper
│   │   ├── schemas.py
│   │   └── routes/{openai_audio.py, native.py, health.py}
│   ├── client.py            # thin httpx client used by CLI when server is running
│   ├── integrations/ollama.py   # M7
│   └── vendor/
│       ├── tiny_voca_ar/    # vendored front end (Apache-2.0, keep headers)
│       └── catt_tashkeel/   # vendored diacritizer
├── tests/
│   ├── unit/ ...
│   ├── integration/ ...     # marked @pytest.mark.slow (download real models)
│   └── fixtures/{ar_short.wav, ...}
├── docker/
│   ├── Dockerfile
│   └── docker-compose.yml
├── hub/                     # M6: static site generator for the model library
└── .github/workflows/{ci.yml, docker.yml}
```

---

## 4. Core design

### 4.1 Model manifest (`registry/models.yaml`)
```yaml
models:
  - name: tiny-voca-ar
    task: tts
    engine: tiny_voca_onnx
    repo: oddadmix/tiny-voca-arabic
    revision: main            # pin to a commit sha once verified
    files: ["onnx/model.onnx", "onnx/model.json", "config.json"]   # allow_patterns for snapshot_download (verified)
    assets:                   # non-HF downloads (url + sha256 + unpack)
      - {url: "https://github.com/abjadai/catt/releases/download/v2/ed_model_onnx.zip", sha256: 75d2a636…, unpack: zip, dest: catt/ed_model}
    dialects: [msa]
    languages: [ar]
    voices: [{id: "0", name: "a000"}]
    sample_rate: 24000
    size_mb: 25
    license: Apache-2.0
    gated: false
    requires_extra: null
    description_ar: "نموذج تحويل نص إلى كلام بالعربية الفصحى، صغير وسريع على المعالج"
    description_en: "Tiny, fast MSA text-to-speech (CPU)."
  - name: cohere-ar
    task: stt
    engine: cohere_asr
    repo: CohereLabs/cohere-transcribe-arabic-07-2026
    dialects: [msa, gulf, egyptian, levantine, maghrebi]
    languages: [ar, en]
    size_mb: 4200
    license: Apache-2.0
    gated: true
    requires_extra: cohere
  - name: whisper-turbo
    task: stt
    engine: faster_whisper
    repo: deepdml/faster-whisper-large-v3-turbo-ct2
    languages: [ar, en, "*"]
    gated: false
  - name: whisper-small
    task: stt
    engine: faster_whisper
    repo: Systran/faster-whisper-small
    gated: false
```
- `ModelSpec` pydantic model validates this. Users may add `~/.rawi/models.local.yaml` to register custom models (same schema) — this is the seed of community contributions.
- Model reference syntax: `name` or `name:revision`. Unknown name → helpful error listing close matches (difflib).
- Defaults: `default_tts: tiny-voca-ar`, `default_stt: whisper-turbo` (ungated so first run works); docs recommend `cohere-ar` for best accuracy.

### 4.2 Local store (`registry/store.py`)
- Root: `RAWI_HOME` (default `~/.rawi`); models under `~/.rawi/models/<name>/`.
- Use `huggingface_hub.snapshot_download(repo_id, revision, allow_patterns, local_dir=...)`; write `rawi.json` with spec, resolved revision sha, size, pulled_at.
- `pull` is idempotent; shows Rich progress; on 401/403 for gated repos print: "Accept the model terms at https://huggingface.co/<repo> and set HF_TOKEN".
- `list` reads `rawi.json` files; `rm` deletes the folder (confirm unless `--yes`); `show` prints spec + local status.

### 4.3 Engine interfaces (`engines/base.py`)
```python
@dataclass
class SpeechResult:  audio: np.ndarray; sample_rate: int
@dataclass
class TranscriptResult: text: str; language: str; duration_s: float; segments: list[Segment] | None = None

class Engine(ABC):
    def __init__(self, spec: ModelSpec, model_dir: Path, device: str): ...
    @abstractmethod
    def load(self) -> None: ...
    @abstractmethod
    def unload(self) -> None: ...
    @property
    def memory_estimate_mb(self) -> int: ...

class TTSEngine(Engine):
    @abstractmethod
    def synthesize(self, text: str, voice: str | None, speed: float = 1.0, **opts) -> SpeechResult: ...
    def synthesize_stream(self, ...) -> Iterator[SpeechResult]:  # default: per-sentence chunks
        ...

class STTEngine(Engine):
    @abstractmethod
    def transcribe(self, audio: np.ndarray, sample_rate: int, language: str | None = "ar", **opts) -> TranscriptResult: ...
```
- Engines are synchronous; the server calls them via `anyio.to_thread.run_sync`.
- `engines/factory.py` maps `engine` string → class with **lazy imports** so torch is never imported unless needed.
- Design so engines could later run out-of-process (keep inputs/outputs plain numpy/dataclasses; no FastAPI types inside engines).

### 4.4 Model manager (`manager.py`)
- `async get(name) -> Engine`: loads on first use (per-model `asyncio.Lock` to avoid double-loading).
- `keep_alive` per request (default `5m`, `-1` = forever, `0` = unload after request), like Ollama.
- Background reaper task every 15 s unloads expired models.
- `max_loaded_models` (default 3) → LRU eviction.
- One inference at a time per model (`asyncio.Semaphore(1)`), configurable.
- `ps()` returns loaded models, device, memory estimate, expires_at.

### 4.5 Text handling for TTS (`text/arabic.py`)
- Normalize: Unicode NFC, unify Arabic/Persian digits, strip tatweel, collapse whitespace.
- Split into sentences on `. ! ? ؟ … \n` (keep punctuation for prosody). Commas / `؛` / `:` split a sentence only when it is over the phoneme budget (matches the reference demo; splitting every comma hurts prosody).
- Phoneme-budget chunking: after phonemizing, if a sentence exceeds the budget (`max_tokens - 12` from `onnx/model.json`, as the demo does; ~480), split further on commas / word boundaries.
- Concatenate chunk audio with a short silence (120 ms default as in the reference demo, configurable); scale to a 0.99 peak if the synth overshoots.
- Warn (log + `X-Rawi-Warnings` header) when non-Arabic text was skipped.

### 4.6 Audio I/O (`audio/io.py`)
- Decode: try `soundfile` (wav/flac/ogg); else if `ffmpeg` on PATH, pipe through ffmpeg to 16 kHz mono f32; else return a 415 error explaining ffmpeg is needed for that format.
- Downmix to mono; resample with `soxr` to the engine's expected rate (16 kHz for STT).
- Encode: `wav` (PCM16, default), `flac`, `pcm` (raw s16le), `mp3`/`opus`/`aac` only if ffmpeg exists (else 400 with message).
- Upload limit: `RAWI_MAX_UPLOAD_MB` default 100.

### 4.7 HTTP API (`server/`)
Default bind `127.0.0.1:11435` (Ollama uses 11434). Env `RAWI_HOST`, `RAWI_PORT`. Optional `RAWI_API_KEY` → require `Authorization: Bearer`.

**OpenAI-compatible**
- `POST /v1/audio/speech` — JSON `{model, input, voice?, response_format?="wav", speed?=1.0}`; also accept OpenAI aliases: `model: "tts-1"|"tts-1-hd"` → default TTS; any unknown `voice` (e.g. "alloy") → model default voice. Returns audio bytes with correct `Content-Type`. Optional `stream: true` → chunked transfer per sentence (wav header first or raw pcm).
- `POST /v1/audio/transcriptions` — multipart `{file, model, language?="ar", response_format?="json"|"text"|"verbose_json", prompt?, temperature?}`; `model: "whisper-1"` → default STT. `verbose_json` includes `duration`, `language`, and `segments` only if the engine provides them.
- `POST /v1/audio/translations` — return 501 in v1 (documented).
- `GET /v1/models` — OpenAI list format of **pulled** models (with `task` extra field).

**Native (Ollama-style)**
- `POST /api/pull {name}` — NDJSON progress stream.
- `GET /api/tags` — local models. `POST /api/show {name}`. `DELETE /api/delete {name}`. `GET /api/ps`.
- `GET /health` → `{status, version}`; `GET /` → plain "Rawi is running".

Errors: consistent JSON `{"error": {"message", "type", "code"}}` (OpenAI shape). Map: model not pulled → 404 with hint `rawi pull <name>`; missing extra → 400; gated/no token → 401; bad audio → 415/422.

### 4.8 CLI (`cli.py`)
```
rawi serve [--host] [--port] [--keep-alive 5m] [--device auto|cpu|mps]
rawi pull <model> [--yes]
rawi list [--task tts|stt]                # downloaded models
rawi rm <model> [--yes]
rawi show <model>
rawi ps                                  # via server
rawi run <tts-model> "النص" [-o out.wav] [--speed 1.0] [--play]
rawi run <tts-model> -f input.txt -o out.wav
rawi run <stt-model> audio.wav [--language ar] [--format text|json]
rawi models [--task tts|stt]              # all manifest entries (pulled or not)
rawi models available                    # alias of rawi models, kept for old scripts
rawi version
```
- `run` behavior: if a server is reachable on the configured port, send the request to it (reuses loaded model); otherwise load in-process. Auto-pull if model missing, after a prompt (`--yes` to skip).
- Missing extras (added 2026-12-06): `pull`, and `run` when it runs in-process, check the model's `requires_extra` against the requirements in Rawi's package metadata (`rawi/extras.py`). If any are missing or too old, show the exact command (`uv pip install --python <this python> ...`, else `python -m pip install ...`) and run it after a prompt (`--yes` to skip). Only the extra's packages are installed, never `rawi-speech` itself, so editable installs stay editable. Saying no gives the usual `MissingExtraError`. The server never installs packages.
- `--play`: on macOS use `afplay`; elsewhere print the path.
- Look (added 2026-12-06): `rawi` and `rawi --help` print a RAWI ASCII banner above the help; yes/no prompts use the same palette (`rawi/ui.py`). `rawi models` and `rawi list` end with hints pointing to each other and to `rawi pull`. The user guide is `docs/CLI.md`.
- Arabic text in terminals: print with Rich; don't attempt bidi reshaping in v1.

### 4.9 Config (`config.py`)
`RAWI_HOME, RAWI_HOST, RAWI_PORT, RAWI_DEVICE, RAWI_KEEP_ALIVE, RAWI_MAX_LOADED_MODELS, RAWI_DEFAULT_TTS, RAWI_DEFAULT_STT, RAWI_API_KEY, RAWI_MAX_UPLOAD_MB, RAWI_LOG_LEVEL, HF_TOKEN, OLLAMA_HOST`. Env overrides `~/.rawi/config.toml`.

---

## 5. Milestones (execute in order)

Each milestone ends with: tests green (`uv run pytest -m "not slow"`), `ruff check`, `ruff format --check`, `mypy`, and a short entry in `CHANGELOG.md`. Commit per logical step.

### M0 — Scaffold (½ day)
- `uv init` src layout, `pyproject.toml` with extras, entry point `rawi = "rawi.cli:app"`.
- Typer app with `version`; `config.py`; logging setup (Rich handler).
- ruff/mypy/pytest config; GitHub Actions CI (ubuntu + macos-latest Apple Silicon, Python 3.11; macos-14 runner no longer supported) running non-slow tests.
- LICENSE (Apache-2.0), NOTICE stub, README skeleton (EN + AR).
- **Accept:** `uv run rawi version` prints version; CI green.

### M1 — Registry & store (1 day)
- `ModelSpec`, manifest loading (built-in + local override), validation tests.
- `store.py`: pull/list/rm/show with `snapshot_download`, metadata file, gated error message.
- CLI: `pull`, `list`, `rm`, `show`, `models available`.
- **First task inside M1:** inspect the actual file lists of each repo (`huggingface_hub.list_repo_files`) and fix `files`/`allow_patterns` in `models.yaml` so pulls download only what's needed.
- **Accept:** `rawi pull tiny-voca-ar` downloads ~115 MB (model ~21 MB + CATT diacritizer ~86 MB zip / ~93 MB unpacked; originally <30 MB before the CATT size was known); `rawi list` shows it; `rawi rm` removes it; unit tests mock `snapshot_download`.

### M2 — TTS engine: tiny-voca-arabic (1–2 days)
- Locate the demo Space linked from the model card; vendor `tiny_voca_ar/` and `catt_tashkeel/` into `src/rawi/vendor/` with license headers + NOTICE entries. Remove Gradio/app code. Record source Space + commit sha in `vendor/README.md`.
- CATT's weights come from GitHub releases `abjadai/catt` v2 (verified); they are an `assets` entry in the manifest so `rawi pull` fetches them — never commit weights to git.
- Check CATT's runtime deps (torch? onnx?). If CATT needs torch, look for an ONNX path or make it optional: without the diacritizer, accept pre-diacritized text and warn. Base install should stay torch-free if at all possible; document the decision in `docs/ARCHITECTURE.md`.
- Implement `TinyVocaEngine` (onnxruntime session, `intra_op_num_threads` configurable), sentence chunking, silence joins, speed/pitch options.
- CLI `rawi run tiny-voca-ar "مرحبًا بكم في راوي" -o hello.wav`.
- **Accept:** produces valid 24 kHz WAV; a 3-paragraph text (>500 phonemes) synthesizes without error; unit tests for text splitting/normalization; slow test synthesizes a sentence and checks duration > 0.5 s and no NaNs.

### M3 — STT engines (2 days)
- `FasterWhisperEngine` (int8 CPU; `language` passthrough; returns segments with timestamps).
- `CohereAsrEngine` (lazy torch import; device resolution `auto→mps→cpu` with fallback on failure; BF16 on MPS if supported, else float32 on CPU; long-form via `audio_chunk_index`).
- `audio/io.py` decode/resample; `audio/vad.py` energy-based trim of leading/trailing silence (Silero VAD = stretch).
- CLI `rawi run whisper-turbo sample.wav`, `rawi run cohere-ar sample.wav`.
- **Accept:** round-trip test (slow): TTS "مرحبا بكم في راوي، منصة الكلام العربي" → STT → normalized CER < 0.25 for both STT engines (normalize: strip tashkeel, unify alef/ya/ta-marbuta). Clear error if `rawi[cohere]` missing or HF token absent.

### M4 — Server & model manager (2 days)
- `ModelManager` with keep_alive, LRU, locks, reaper; unit tests with fake engines (no real models).
- FastAPI app + all routes in §4.7; OpenAI error shape; API key middleware; request logging with latency.
- `rawi serve`, `rawi ps`; CLI `run` uses server when reachable.
- Compatibility tests using the official `openai` Python SDK against a test server with fake engines:
  `client.audio.speech.create(model="tiny-voca-ar", voice="alloy", input="...")` and `client.audio.transcriptions.create(model="whisper-1", file=...)`.
- **Accept:** both SDK calls work; second request to the same model has no load delay; model unloads after keep_alive.
- *Implemented notes:* per-model concurrency is an `anyio.Semaphore` (streaming responses release it from another task, which `CapacityLimiter` forbids); `rawi run --local` bypasses the server.

### M5 — Packaging: Docker + macOS (1 day)
- `docker/Dockerfile`: `python:3.11-slim`, install `ffmpeg`, `uv sync --frozen --no-dev` (base, not cohere) ; non-root user; `RAWI_HOST=0.0.0.0`; volume `/data` as `RAWI_HOME`; `HEALTHCHECK` on `/health`; `EXPOSE 11435`; CMD `rawi serve`.
- Second target/tag `:cohere` that adds `rawi[cohere]` (CPU torch wheels from the PyTorch CPU index to keep size down).
- `docker-compose.yml` with volume + optional `HF_TOKEN`, and an example pairing with Open WebUI.
- GitHub Action building multi-arch (amd64, arm64) images to GHCR on tags.
- macOS: document `uv tool install rawi-speech` / `pipx install rawi-speech` and `brew install ffmpeg`; verify on Apple Silicon (MPS path for Cohere). Homebrew formula = later.
- **Accept:** `docker compose up` → `curl localhost:11435/health` ok; `docker exec ... rawi pull tiny-voca-ar` then a `/v1/audio/speech` curl returns audio; same flow works natively on macOS.
- *Implemented notes:* published on PyPI as `rawi-speech` (0.1.0), so the docs install with `uv tool install rawi-speech` or `pip install rawi-speech`; compose builds `rawi:local` until a GHCR release exists; the acceptance flow is automated in `.github/workflows/docker.yml` (smoke job) and the `macos-latest` integration job. See `docs/INSTALL.md`.

### M6 — Hub, docs & community (1–2 days)
- `docs/API.md` (curl + Python examples, Arabic examples), `docs/MODELS.md` (how to add a model: manifest entry + engine class + tests), `docs/ARCHITECTURE.md`.
- `hub/`: small script that renders `models.yaml` into a static site (plain HTML/Jinja, RTL-aware, Arabic + English) with one card per model: task, dialects, size, license, gated, `rawi pull` command, benchmark field (placeholder). Deploy via GitHub Pages.
- Hugging Face org (e.g. `rawi-ai`, check availability): README describing curated models; later host mirrored/converted weights there.
- README: quick start in 3 commands, Open WebUI setup (TTS/STT engine = OpenAI, base URL `http://host:11435/v1`), synthetic-voice disclosure.
- **Accept:** a new contributor can add a model by following `MODELS.md` alone.
- *Implemented notes:* hub renders with plain string templates (no Jinja); `tests/unit/test_docs.py` executes the MODELS.md examples; HF org card drafted in `hub/huggingface/README.md` (org creation and enabling Pages are owner steps).

### M7 — Stretch: Ollama voice pipeline (1–2 days, only after M0–M6)
- `integrations/ollama.py`: call Ollama `/api/chat` (`OLLAMA_HOST`, default `http://localhost:11434`) with an Arabic LLM (user-chosen, e.g. a Jais/Fanar build available in Ollama).
- `rawi chat --stt whisper-turbo --llm <ollama-model> --tts tiny-voca-ar`: push-to-talk from mic (`sounddevice`, optional extra `rawi[mic]`) → STT → LLM → TTS → play.
- Server endpoint `POST /api/voice` (audio in → audio out) for apps.
- **Accept:** spoken Arabic question gets a spoken Arabic answer end-to-end on a Mac.

---

## 6. Testing strategy
- **Unit (fast, default):** manifest validation, store with mocked hub, text normalization/splitting, audio encode/decode, manager lifecycle with fake engines, API routes with fake engines, OpenAI SDK compatibility.
- **Integration (`-m slow`):** real downloads; TTS synthesis; STT on fixtures; TTS→STT round trip CER. Cohere tests skip unless `HF_TOKEN` set and `rawi[cohere]` installed.
- Fixtures: generate test WAVs with tiny-voca once and commit small (<200 KB) files; never commit model weights.
- Benchmark script `scripts/bench.py`: RTF (real-time factor) and peak RSS per model on the current machine → writes JSON used later by the hub.

## 7. Engineering conventions
- Type hints everywhere; `from __future__ import annotations`.
- No heavy imports at module top level in `cli.py`, `engines/*`, `registry/*` (fast CLI startup; `rawi --help` < 300 ms).
- Logging via `logging`, never `print` outside CLI presentation.
- All user-facing error messages actionable (what happened + exact command to fix).
- Keep vendored code isolated in `vendor/`, unmodified where possible; patches documented in `vendor/README.md`.
- Pin model `revision` to commit SHAs in `models.yaml` once verified, for reproducibility.

## 8. Risks & mitigations
| Risk | Mitigation |
|---|---|
| CATT front end drags in torch / heavy deps | Resolved: CATT runs on onnxruntime only (verified 2026-12-03) |
| Cohere model is gated & 2B (slow on CPU, MPS ops unsupported) | Default STT = ungated whisper-turbo; Cohere opt-in; MPS→CPU fallback |
| Cohere hallucinates on silence | Silence trim now, Silero VAD later |
| tiny-voca is MSA-only, one voice | Document clearly; manifest supports more TTS models later (dialect TTS is the roadmap) |
| Name "Rawi" also used by ConvoZen's Arabic TTS model | Check PyPI/GitHub/HF availability before first publish; keep package name configurable (`project.name`) |
| Licensing of vendored code | Apache-2.0 notices in NOTICE + headers; track source commits |

## 9. Definition of done for v1
- `uv tool install rawi-speech` (or Docker) → `rawi pull tiny-voca-ar` → `rawi run tiny-voca-ar "..."` produces Arabic speech on a Mac in under 2 minutes from a clean machine.
- `rawi serve` works as a drop-in OpenAI audio backend for Open WebUI (TTS + STT).
- CI green on Ubuntu + macOS; multi-arch Docker image published; docs in English and Arabic; static model hub page live.
