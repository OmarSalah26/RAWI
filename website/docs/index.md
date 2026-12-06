---
hide:
  - navigation
---

<div class="hero" markdown>

<span class="eyebrow">Local · Open source · OpenAI-compatible</span>

<h1 dir="rtl">راوي: الكلام العربي <span class="copper">على جهازك</span><span class="latin" dir="ltr">Rawi runs Arabic speech models on your own machine</span></h1>

<p class="tagline">Text to speech and speech to text for Arabic, behind an OpenAI-compatible API.
No audio leaves your computer.</p>

[Install Rawi](getting-started/installation.md){ .md-button .md-button--primary }
[Quick start](getting-started/quickstart.md){ .md-button }
[اقرأ بالعربية](ar/index.md){ .md-button }

</div>

## What is Rawi?

Rawi (Arabic for *narrator*, راوي) is a local runtime for Arabic speech models, in the spirit of
[Ollama](https://ollama.com). You download a model with one command, use it from the terminal,
or start a server that speaks the same HTTP API as OpenAI's audio endpoints. Apps that already
talk to OpenAI, such as Open WebUI or the official OpenAI SDKs, work with Rawi by changing one
URL.

Everything runs locally. No text or audio leaves your computer, and there is no account to
create.

```bash
rawi pull tiny-voca-ar                                   # download a text-to-speech model
rawi run tiny-voca-ar "مرحبًا بكم في راوي" -o hello.wav    # speak Arabic text
rawi run whisper-turbo hello.wav                         # transcribe it back
rawi serve                                               # API on http://127.0.0.1:11435/v1
```

## Features

<div class="grid cards" markdown>

-   **Arabic first**

    Models are picked and tuned for Arabic: Modern Standard Arabic, voices for Egyptian, Iraqi,
    Moroccan, Algerian and Saudi speech, Arabic mixed with English, and
    dialect-aware transcription for Egyptian, Levantine, Maghrebi, Iraqi and more. Text is
    normalized, numbers are spelled out and missing diacritics (tashkeel) are added
    automatically.

-   **OpenAI-compatible API**

    `POST /v1/audio/speech` and `POST /v1/audio/transcriptions` behave like OpenAI's endpoints,
    including the `tts-1` and `whisper-1` model aliases, streaming, and OpenAI's error format.

-   **Ollama-style workflow**

    `rawi pull`, `rawi run`, `rawi list`, `rawi ps`, `rawi serve`. Models load on first use and
    unload after an idle timeout (`keep_alive`), so memory is only used while you need it.

-   **Light by default**

    The base install runs on the CPU with ONNX Runtime and CTranslate2, with no PyTorch. Larger
    models (Qwen3-ASR, Cohere, Chatterbox, VoxCPM, F5, Kokoro) are optional extras.

-   **Mac, Windows and Docker ready**

    Native on macOS (Apple Silicon and Intel), Windows and Linux, plus multi-arch Docker images
    with a ready-made Open WebUI setup.

-   **Pinned and reproducible**

    Every built-in model is pinned to an exact Hugging Face commit, so everyone who pulls a
    model gets the same weights.

</div>

## Models at a glance

| Model | Task | Size | Highlights |
| --- | --- | --- | --- |
| `tiny-voca-ar` ★ | Text to speech | 115 MB | Small, fast MSA voice on the CPU (default TTS) |
| `tiny-voca-ar-v2` | Text to speech | 110 MB | Eight MSA voices in four styles |
| `tiny-voca-saudi` | Text to speech | 110 MB | Saudi (Gulf) male voice |
| `supertonic-3` | Text to speech | 400 MB | Ten preset voices, 44.1 kHz, 31 languages |
| `tiny-voca-ar-en` | Text to speech | 115 MB | Arabic with English words mixed in |
| `habibi-egy`, `-irq`, `-mar`, `-alg` | Text to speech | 1.4 GB | One Arabic dialect each (`rawi[f5]`) |
| `lahgtna` | Text to speech | 3.2 GB | Many dialects in one model (`rawi[chatterbox]`) |
| `voxcpm2` | Text to speech | 5.0 GB | 48 kHz, voice designed from a description (`rawi[voxcpm]`) |
| `habibi`, `fasih`, `omnivoice` … | Text to speech | 0.3 to 11 GB | 12 more Arena models with non-commercial licenses, 4 of them Apple Silicon only |
| `whisper-turbo` ★ | Speech to text | 1.6 GB | Fast and accurate, no sign-in needed (default STT) |
| `whisper-dialectal` | Speech to text | 3.1 GB | Fine-tuned on 13 Arabic dialects |
| `qwen3-asr` | Speech to text | 4.1 GB | More accurate than Whisper on Arabic (`rawi[qwen]`) |
| `cohere-ar` | Speech to text | 4.1 GB | Best Arabic accuracy, gated (`rawi[cohere]`) |

★ default for its task. Rawi knows 35 models: 28 for text to speech and 7 for speech to text. The full list, with licenses and when to use each model, is in the
[model catalog](reference/models.md).

## How it fits together

```mermaid
flowchart LR
    A[Your app<br>Open WebUI, OpenAI SDK, curl] -->|HTTP /v1| S[rawi serve]
    C[rawi run] --> S
    C -.->|--local| E
    S --> M[Model manager<br>load, keep_alive, unload]
    M --> E[Engines<br>tiny-voca, Supertonic, F5, Chatterbox,<br>VoxCPM, Kokoro, Whisper, Qwen3, Cohere]
    E --> D[(~/.rawi/models)]
```

Read more in [Architecture](concepts/architecture.md).

## Status

Rawi is in early development (v0.1.0) and is published on PyPI as
[`rawi-speech`](https://pypi.org/project/rawi-speech/): `uv tool install rawi-speech` or
`pip install rawi-speech`. See [Installation](getting-started/installation.md). The API follows OpenAI's audio endpoints, and
the CLI commands are stable in shape but may gain options.

!!! note "Synthetic voice"
    Audio generated by Rawi's text-to-speech models is synthetic. Please tell listeners when
    audio they hear was generated. Every API response carries the header
    `X-Rawi-Synthetic: true`. See [Synthetic voice disclosure](about/synthetic-voice.md).
