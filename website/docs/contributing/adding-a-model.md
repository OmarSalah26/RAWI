# Adding a model

A Rawi model is two things:

- A **manifest entry**: where to download the model and how to describe it.
- An **engine**: the Python class that runs it.

If an existing engine can run your model, you only write the manifest entry, and you can try it
without touching Rawi's code.

## Engines available today

| Engine | Task | Runs | Extra |
| --- | --- | --- | --- |
| `tiny_voca_onnx` | TTS | tiny-voca-arabic ONNX exports and fine-tunes (CATT diacritizer + MSA phonemizer) | |
| `tiny_voca_cs_onnx` | TTS | tiny-voca code-switching models (Arabic with English words, dizione English phonemizer) | |
| `supertonic_onnx` | TTS | Supertonic ONNX models with preset voice styles | |
| `f5_tts` | TTS | F5-TTS checkpoints with a reference clip and transcript (SILMA, Habibi, Arabic F5); several voices via `ref_audio:<voice>`; options `arch`, `ckpt`, `vocab`, `ref_audio`, `ref_text`, `nfe_step` | `f5` |
| `chatterbox` | TTS | Chatterbox Multilingual checkpoints and fine-tunes (`t3_file`, `repetition_penalty` options) | `chatterbox` |
| `voxcpm` | TTS | VoxCPM 2 with voice-design descriptions | `voxcpm` |
| `xtts` | TTS | Coqui XTTS v2 and fine-tunes (built-in speakers, or a `latents` file of speaker latents) | `xtts` |
| `speecht5` | TTS | SpeechT5 TTS fine-tunes with an x-vector speaker (`xvector_row` option) | `speecht5` |
| `omnivoice` | TTS | OmniVoice with tag-designed voices | `omnivoice` |
| `mlx_audio` | TTS | mlx-audio models on Apple Silicon (Voxtral, Higgs, Fish, MOSS), optional `ref_audio` | `mlx` |
| `kokoro` | TTS | Kokoro / StyleTTS 2 fine-tunes (CATT + espeak-ng front end; `weights` option, one `.pt` file per voice) | `kokoro` |
| `faster_whisper` | STT | Any CTranslate2 Whisper conversion (`*-ct2`, `Systran/faster-whisper-*`) | |
| `qwen3_asr` | STT | Transformers-native Qwen3-ASR checkpoints (`Qwen/Qwen3-ASR-*-hf`) | `qwen` |
| `sirocco_asr` | STT | Sirocco-ASR checkpoints (Cohere ASR + CTC head, the repo's `modeling_hybrid.py` via `trust_remote_code`); options `digits`, `latin`, `dtype` | `sirocco` |
| `cohere_asr` | STT | Cohere Transcribe checkpoints | `cohere` |

So a new Whisper fine-tune in CTranslate2 format, a new tiny-voca fine-tune, a new F5-TTS dialect
checkpoint or a new Chatterbox fine-tune needs no code at all, only a manifest entry.

The PyTorch TTS engines share `engines/tts/torch_base.py` (`TorchTTSEngine`): it checks the
extra, picks CUDA → MPS → CPU (the MLX engine overrides the `_devices()` / `_seed()` hooks), normalizes text, reads numbers in Arabic, splits sentences and
streams them. A new PyTorch engine subclasses it and implements `_load_model(device)`,
`_unload_model()` and `_generate(piece, voice, speed, opts)`.

## 1. Check the model

On the model's Hugging Face page, confirm:

- **License**: it allows local use and use of the outputs. Note it exactly (`Apache-2.0`, `MIT`,
  `CC-BY-4.0`, …). Rawi never ships weights, but users need to know the terms.
- **Gating**: if you must click "Agree" to see the files, it is gated (`gated: true`) and users
  need `HF_TOKEN`.
- **Files** the engine needs, so `rawi pull` downloads only those, not training checkpoints.
- **The commit SHA** you tested (the "History" tab, or `huggingface_hub.model_info(repo).sha`).
  Pin it as `revision` so everyone gets the same weights.
- Sample rate, languages, Arabic dialects, and download size in MB.

## 2. Try it locally

Add an entry to `~/.rawi/models.local.yaml`. It uses the same schema as the built-in file;
entries there add to, or override, built-in ones.

```yaml
models:
  - name: whisper-my-finetune        # what users type: lowercase, digits, . _ -
    task: stt                        # tts or stt
    engine: faster_whisper           # one of the engines above
    repo: someone/whisper-arabic-ct2
    revision: 0123456789abcdef0123456789abcdef01234567   # the commit you tested
    files: ["model.bin", "*.json", "*.txt"]               # glob patterns to download
    languages: [ar]
    dialects: [egyptian]
    sample_rate: 16000
    size_mb: 1530
    license: Apache-2.0
    gated: false
    description_en: "Whisper fine-tuned on Egyptian Arabic."
    description_ar: "نموذج Whisper مدرب على اللهجة المصرية"
```

Then:

```bash
rawi models available               # your entry is listed
rawi pull whisper-my-finetune
rawi run whisper-my-finetune sample.wav
```

A TTS example on the tiny-voca engine, with a per-model option:

```yaml
models:
  - name: tiny-voca-egyptian
    task: tts
    engine: tiny_voca_onnx
    repo: someone/tiny-voca-arabic-egyptian
    revision: 0123456789abcdef0123456789abcdef01234567
    files: ["onnx/model.onnx", "onnx/model.json", "config.json"]
    assets:
      - url: https://github.com/abjadai/catt/releases/download/v2/ed_model_onnx.zip
        sha256: 75d2a6360725c7e0bbb238b5a950f621fb8e30b21ad7c65e91e0f36759bcb3ce
        unpack: zip
        dest: catt/ed_model
        size_mb: 86
    voices: [{id: "0", name: egyptian-female}]
    options: {case_endings: false}   # dialect voices usually drop MSA case endings
    sample_rate: 24000
    dialects: [egyptian]
    languages: [ar]
    license: Apache-2.0
```

### Field reference

Fields are validated strictly: an unknown field is an error, and Rawi tells you which one.

| Field | Required | Meaning |
| --- | --- | --- |
| `name` | yes | Unique id users type |
| `task` | yes | `tts` or `stt` |
| `engine` | yes | Engine key (table above) |
| `repo` | yes | Hugging Face `owner/name` |
| `revision` | | Commit SHA (preferred), tag or branch. Default `main` |
| `files` | | Download patterns. Omit to download the whole repo |
| `assets` | | Extra files from plain URLs: `url`, `sha256`, `dest` (relative), optional `unpack: zip`, `size_mb` |
| `voices` | TTS | List of `{id, name}`. The first is the default |
| `options` | | Default engine options, e.g. `{case_endings: false}` for tiny-voca |
| `sample_rate`, `size_mb`, `languages`, `dialects`, `license`, `gated` | | Shown by `rawi show`, `/api/show` and the docs |
| `requires_extra` | | Optional dependency group (`cohere`, `qwen`). Rawi refuses with the install command if missing |
| `description_en`, `description_ar` | | One line each |

To make your model the one that `tts-1` or `whisper-1` maps to, set `RAWI_DEFAULT_TTS` or
`RAWI_DEFAULT_STT` (see [Configuration](../reference/configuration.md)).

When it works and you want to share it, move the entry into `src/rawi/registry/models.yaml` and
open a pull request.

## 3. Write an engine (only if none fits)

An engine is a synchronous class: numpy audio in, dataclasses out. No FastAPI, no asyncio; the
server runs engines in a worker thread. Import heavy libraries **inside `load()`**, never at the
top of the module, so `rawi --help` stays fast and the base install works without them.

Create `src/rawi/engines/stt/my_engine.py` (or `engines/tts/…`). A complete STT skeleton:

```python
"""My ASR engine: what it runs and on which devices."""

from __future__ import annotations

import logging
from typing import Any

from rawi.engines.base import Segment, STTEngine, TranscriptResult
from rawi.errors import ModelNotPulledError

log = logging.getLogger("rawi.engines.my_engine")
SAMPLE_RATE = 16000


class MyEngine(STTEngine):
    """Options arrive as keyword arguments in ``self.opts`` (e.g. ``threads``)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)  # sets spec, model_dir, device, opts, loaded=False
        self._model: Any = None

    def load(self) -> None:
        if self.loaded:
            return
        weights = self.model_dir / "model.bin"
        if not weights.is_file():
            raise ModelNotPulledError(self.spec.name)  # tells the user: rawi pull <name>
        # import my_asr_library            # heavy import goes HERE, not at the top
        # self._model = my_asr_library.load(weights, device=self.device)
        self._model = object()
        self.loaded = True
        log.info("loaded %s", self.spec.name)

    def unload(self) -> None:
        self._model = None  # drop references so memory is freed
        self.loaded = False

    def transcribe(
        self, audio: Any, sample_rate: int, language: str | None = "ar", **opts: Any
    ) -> TranscriptResult:
        from rawi.audio.io import resample

        if not self.loaded:
            self.load()
        audio = resample(audio, sample_rate, SAMPLE_RATE)  # float32 mono in [-1, 1]
        duration = len(audio) / SAMPLE_RATE
        text = ""  # text = self._model.transcribe(audio, language=language)
        return TranscriptResult(
            text=text,
            language=language or "ar",
            duration_s=duration,
            segments=[Segment(0.0, duration, text)],
        )
```

A **TTS engine** subclasses `TTSEngine` and implements
`synthesize(text, voice=None, speed=1.0, **opts) -> SpeechResult(audio, sample_rate, warnings)`.
Also:

- Streaming works with no extra code: the default `synthesize_stream` splits the text into
  sentences and clauses and calls `synthesize` on each piece. If the engine can do better (its
  own text front end, or a model that streams natively), override `synthesize_stream` and yield
  one `SpeechResult` per piece. `rawi.engines.base.stream_pieces` does the clause splitting and
  places the pauses between pieces, and is what the built-in engines use. Honor
  `split_clauses=False` in `opts` (the non-streaming path passes it to keep whole sentences).
- Expose a `sample_rate` attribute.
- Put anything the user should know (a skipped span, a voice fallback) in `warnings`. The API
  returns them in `X-Rawi-Warnings`.
- `rawi.text.arabic` has `normalize`, `split_sentences`, `split_clauses` and `chunk_by_budget`
  for Arabic text.

**Errors**: raise subclasses of `rawi.errors.RawiError` with a `fix=` that names the exact
command (`InvalidInputError`, `ModelNotPulledError`, `EngineUnavailableError`,
`MissingExtraError`, …). The CLI and the API render them for you.

Register the engine in `src/rawi/engines/factory.py`:

```python
ENGINES: dict[str, str] = {
    # ...
    "my_engine": "rawi.engines.stt.my_engine:MyEngine",
}
```

**Heavy dependencies** go in an optional extra, never the base install:

1. Add the group under `[project.optional-dependencies]` in `pyproject.toml`, and run `uv lock`.
2. List its import names in `EXTRA_MODULES` in `src/rawi/registry/manifest.py`.
3. Set `requires_extra:` in the manifest entry.
4. Document the install command on the [installation page](../getting-started/installation.md#optional-extras).

**Third-party code** you need to copy (a phonemizer, a text front end) goes only in
`src/rawi/vendor/<name>/` with its license header kept, plus entries in `NOTICE` and
`src/rawi/vendor/README.md` (source URL and commit SHA). Mark every change with `# rawi patch`.

## 4. Tests

- **Unit tests (required, fast, no downloads)** in `tests/unit/`: replace the loaded model with a
  fake object and test your engine's logic (resampling, chunking, warnings, errors). See
  `tests/unit/test_stt_engines.py` and `tests/unit/test_engines.py`. Make sure
  `test_factory_imports_no_torch` still passes.
- **Integration test (required)** in `tests/integration/`, marked
  `pytestmark = pytest.mark.slow`: pull the real model and run it. For STT, transcribe speech
  synthesized by `tiny-voca-ar` and assert a character error rate with `rawi.text.metrics.cer`.
  For TTS, transcribe your output with `whisper-turbo`. Gated models must skip cleanly without
  `HF_TOKEN`.
- Fixtures stay under 200 KB. Never commit weights or large audio.

## 5. Pull request checklist

- [ ] Manifest entry with a pinned commit SHA, license, size and descriptions in English and
      Arabic.
- [ ] Engine registered (if new), heavy imports inside `load()`.
- [ ] Unit and integration tests; `ruff`, `mypy` and `pytest -m "not slow"` pass.
- [ ] A line in `CHANGELOG.md`.
- [ ] The [model catalog](../reference/models.md) page updated.
- [ ] In the PR description: the license, the pinned commit, the download size, and the CER (STT)
      or a sample you listened to (TTS), plus the machine you tested on.
