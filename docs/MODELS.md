# Adding a model to Rawi

A model is a **manifest entry** (where to download it and how to describe it) plus an **engine**
(the Python class that runs it). If an existing engine can run your model, you only write the
manifest entry. This guide walks through both, then the tests and docs a pull request needs.

Engines today:

| Engine | Task | Runs | Extra |
| --- | --- | --- | --- |
| `tiny_voca_onnx` | TTS | tiny-voca-arabic ONNX exports (CATT diacritizer + phonemizer) | |
| `tiny_voca_neural_onnx` | TTS | tiny-voca-neural ONNX exports (tokens, stress, voice, speed); front end imported from the pulled `code/`, espeak-ng fork compiled by `rawi pull` via `Engine.after_pull` | |
| `tiny_voca_cs_onnx` | TTS | tiny-voca code-switching ONNX exports (CATT + MSA rules for Arabic, dizione for English; needs the repo's `phonemizer/` files) | |
| `faster_whisper` | STT | any CTranslate2 Whisper conversion (`*-ct2`, `Systran/faster-whisper-*`) | |
| `tinyasr` | STT | TinyASR `.tzf` packs through its WebAssembly runtime (`options`: `model`, `vad`, `wasm`) | |
| `cohere_asr` | STT | Cohere Transcribe checkpoints (transformers) | `cohere` |
| `cohere2_asr` | STT | Cohere Transcribe 2 checkpoints (`cohere_asr_v2`, transformers >= 5.27); `options.transcript_mode`: `verbatim` or `clean` | `cohere` |
| `gemma4_aura` | STT | EgyTalk-AURA (Gemma 4 audio fine-tune with layer fusion, remote code pinned); returns the transcript plus `analysis` (speakers, emotion, noise) | `aura` |
| `supertonic_onnx` | TTS | Supertonic 3 ONNX graphs | |
| `qwen3_asr` | STT | Qwen3-ASR transformers checkpoints | `qwen` |
| `chatterbox` | TTS | Chatterbox Multilingual checkpoints and fine-tunes (`options.t3_file`) | `chatterbox` |
| `voxcpm` | TTS | VoxCPM / VoxCPM 2 | `voxcpm` |
| `masry_speech` | TTS | Masry-Speech, a LoRA adapter on VoxCPM 2 (`base_model: voxcpm2`) with its own Egyptian text normalizer; `options`: `cfg_value`, `steps`, `ref_audio:<voice>` | `voxcpm` |
| `f5_tts` | TTS | F5-TTS checkpoints with a reference clip (`options`: `arch`, `ckpt`, `vocab`, `ref_audio`, `ref_text`, `dialect`, `tashkeel`, `cfg_strength`; per voice: `ref_audio:<voice>` etc.) | `f5` |
| `kokoro` | TTS | Kokoro/StyleTTS2 Arabic fine-tunes (espeak-ng + CATT front end) | `kokoro` |
| `xtts` | TTS | Coqui XTTS v2 and fine-tunes; built-in speakers or `options.latents` (precomputed voice), optional CATT `tashkeel` | `xtts` |
| `speecht5` | TTS | SpeechT5 TTS checkpoints with the HiFi-GAN vocoder and an x-vector parquet (assets) | `speecht5` |
| `omnivoice` | TTS | OmniVoice; voices are voice-design tag lists (`male, middle-aged, moderate pitch`) | `omnivoice` |
| `mlx_audio` | TTS | any TTS model mlx-audio loads (Voxtral, Higgs TTS 3, Fish S2, ...); `options.voice` preset or `ref_audio`/`ref_text`; Apple Silicon only | `mlx` |

The torch TTS engines share `rawi/engines/tts/torch_base.py` (device fallback, sentence
splitting, number reading, silence between sentences); a new one only implements loading and
one-piece generation.

## 1. Check the model

Before writing anything, confirm on the model's Hugging Face page:

- **License** allows redistribution of outputs and local use. Note it exactly (`Apache-2.0`,
  `MIT`, `CC-BY-4.0`, …). Rawi never ships weights, but users need to know the terms.
- **Gating**: if you must click "Agree" to see the files, it is gated (`gated: true`); users then
  need `HF_TOKEN`.
- **Files** the engine needs, so `rawi pull` downloads only those (not training checkpoints).
- **The commit SHA** you tested (the "History" tab, or `huggingface_hub.model_info(repo).sha`).
  Pin it as `revision` so everyone gets the same weights.
- Sample rate, languages and Arabic dialects it handles, and its download size in MB.

## 2. Add the manifest entry

Try it locally first, without touching the repository, in `~/.rawi/models.local.yaml` (same schema
as the built-in file; entries there add to or override built-in ones):

```yaml
models:
  - name: whisper-medium            # what users type: lowercase, digits, . _ -
    task: stt                       # tts or stt
    engine: faster_whisper          # a key of ENGINES in src/rawi/engines/factory.py
    repo: Systran/faster-whisper-medium
    revision: main                  # replace with the commit SHA you tested
    files: ["model.bin", "*.json", "*.txt"]               # glob patterns to download
    languages: [ar, en, "*"]        # "*" = multilingual
    dialects: []                    # e.g. [msa, gulf, egyptian, levantine, maghrebi]
    sample_rate: 16000
    size_mb: 1530                   # sum of the downloaded files
    license: MIT
    gated: false
    description_en: "Whisper medium (faster-whisper): between small and turbo."
    description_ar: "نموذج Whisper متوسط الحجم"
```

Then:

```bash
rawi models        # your entry is listed
rawi pull whisper-medium
rawi run whisper-medium sample.wav
```

Field reference (validated strictly: unknown fields are an error):

| Field | Required | Meaning |
| --- | --- | --- |
| `name` | yes | unique id users type |
| `task` | yes | `tts` or `stt` |
| `engine` | yes | engine key |
| `repo` | yes | Hugging Face `owner/name` |
| `revision` | | commit SHA (preferred), tag or branch; default `main` |
| `files` | | download patterns; omit to download the whole repo |
| `assets` | | extra files from plain URLs: `url`, `sha256`, `dest` (relative), optional `unpack: zip`, `size_mb` |
| `base_model` | | for an adapter: the built-in model it sits on. `rawi pull` fetches both; the engine finds it in the neighbouring folder |
| `voices` | TTS | list of `{id, name}`; the first is the default |
| `sample_rate`, `size_mb`, `languages`, `dialects`, `license`, `gated` | | shown by `rawi show`, `/api/show` and the model hub |
| `requires_extra` | | optional dependency group, e.g. `cohere`; `rawi pull` refuses with the install command if missing |
| `description_en`, `description_ar` | | one line each, for the CLI and the hub |

When it works, move the entry into `src/rawi/registry/models.yaml` for your pull request.

## 3. Write an engine (only if none fits)

An engine is a synchronous class: numpy audio in, dataclasses out. No FastAPI, no asyncio; the
server runs engines in a worker thread. Import heavy libraries **inside `load()`**, never at the top
of the module, so `rawi --help` stays fast and the base install works without them.

Create `src/rawi/engines/stt/my_engine.py` (or `engines/tts/…`). A complete STT example:

```python
# docs-example: engine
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

A TTS engine subclasses `TTSEngine` instead and implements
`synthesize(text, voice=None, speed=1.0, **opts) -> SpeechResult(audio, sample_rate, warnings)`.
Override `synthesize_stream` to yield one `SpeechResult` per sentence (streaming responses use it),
expose a `sample_rate` property, and put anything the user should know (a skipped span, a voice
fallback) in `warnings`: the API returns them in `X-Rawi-Warnings`. `rawi.text.arabic` has
`normalize`, `split_sentences` and `chunk_by_budget` for Arabic text.

Errors: raise subclasses of `rawi.errors.RawiError` with a `fix=` that names the exact command
(`InvalidInputError`, `ModelNotPulledError`, `EngineUnavailableError`, `MissingExtraError`, …).
The CLI and the API render them for you.

Register the engine in `src/rawi/engines/factory.py`:

```python
ENGINES: dict[str, str] = {
    ...
    "my_engine": "rawi.engines.stt.my_engine:MyEngine",
}
```

**Heavy dependencies** go in an optional extra, never the base install: add the group under
`[project.optional-dependencies]` in `pyproject.toml`, list its import names in
`EXTRA_MODULES` in `src/rawi/registry/manifest.py`, set `requires_extra:` in the manifest entry,
and add the extra's install command to `docs/INSTALL.md`. Run `uv lock` after editing
`pyproject.toml`.

**Third-party code** you need to copy (a phonemizer, a text front end) goes only in
`src/rawi/vendor/<name>/` with its license header kept, plus an entry in `NOTICE` and in
`src/rawi/vendor/README.md` (source URL and commit SHA). Mark every change with `# rawi patch`.

## 4. Tests

- **Unit tests (required, fast, no downloads)** in `tests/unit/`: replace the loaded model with a
  fake object and test your engine's logic (resampling, chunking, warnings, errors). See
  `tests/unit/test_stt_engines.py` and `tests/unit/test_engines.py` for the pattern. Also check
  `tests/unit/test_engines.py::test_factory_imports_no_torch` still passes.
- **Integration test (required)** in `tests/integration/`, marked `pytestmark = pytest.mark.slow`:
  pull the real model and run it. For STT, transcribe speech synthesized by `tiny-voca-ar` and
  assert a character error rate with `rawi.text.metrics.cer`; for TTS, transcribe your output with
  `whisper-turbo`. Gated models must skip cleanly without `HF_TOKEN`.
- Fixtures stay under 200 KB, and never commit weights or large audio.

```bash
uv run pytest -m "not slow"            # must pass
uv run pytest -m slow -k my_engine     # real model, needs network
uv run ruff check . && uv run ruff format --check . && uv run mypy src/rawi
```

## 5. Docs and the pull request

- Add a line to `CHANGELOG.md` under *Unreleased*.
- If you added an engine, add it to the table at the top of this file.
- Run `uv run python hub/build.py` and open `hub/_site/index.html` to check the model's card.
- In the PR description, give the license, the commit you pinned, the download size, and the
  CER (STT) or a sample you listened to (TTS), plus the machine you tested on.
