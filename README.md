<div align="center">

<img src="https://raw.githubusercontent.com/OmarSalah26/RAWI/main/docs/assets/rawi-poster.svg" alt="Rawi (راوي): Arabic speech models running on your own machine. Text-to-speech and speech-to-text with an OpenAI-compatible API." width="100%">

<br>

[![CI](https://github.com/OmarSalah26/RAWI/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/OmarSalah26/RAWI/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/rawi-speech?style=flat&color=a8784f&label=pypi)](https://pypi.org/project/rawi-speech/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-a8784f?style=flat)](https://github.com/OmarSalah26/RAWI/blob/main/LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-3a3a3c?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![Platforms](https://img.shields.io/badge/macOS%20%C2%B7%20Linux%20%C2%B7%20Windows%20%C2%B7%20Docker-3a3a3c?style=flat)](https://omarsalah26.github.io/RAWI-docs/getting-started/installation/)
[![OpenAI-compatible](https://img.shields.io/badge/API-OpenAI--compatible-a8784f?style=flat)](https://github.com/OmarSalah26/RAWI/blob/main/docs/API.md)

**[Install](#installation)** · **[Quick start](#quick-start)** · **[Models](#models)** · **[API](#use-it-from-your-apps)** · **[Docs](https://omarsalah26.github.io/RAWI-docs/)** · **[Model hub](https://omarsalah26.github.io/RAWI-docs/hub/)** · **[العربية](#راوي-بالعربية)**

</div>

---

**Rawi** (راوي, *"the narrator"*) is an Ollama-style runtime for **Arabic text-to-speech (TTS)
and speech-to-text (STT)**. `rawi pull` a model, `rawi run` it from the terminal, or
`rawi serve` an **OpenAI-compatible API** that Open WebUI, the OpenAI SDKs and any other OpenAI
client can call by changing one URL.

> [!NOTE]
> Everything runs locally. No text or audio leaves your computer, and you don't need an account.

## Why Rawi

- 🗣️ **Arabic first**: voices for MSA, Saudi, Egyptian, Iraqi, Moroccan and more; transcription
  across dialects. Numbers are spelled out and missing tashkeel is added.
- 🔌 **OpenAI-compatible**: `/v1/audio/speech` and `/v1/audio/transcriptions`, with the `tts-1` /
  `whisper-1` aliases, streaming and OpenAI's error format.
- 🦙 **Ollama-style**: `pull`, `run`, `list`, `ps`, `serve`. Models load on first use and unload
  when idle.
- 🪶 **Light base install**: 10 models run on the CPU with no PyTorch. Heavier models are opt-in
  extras.
- 💻 **macOS, Windows, Linux and Docker**, plus a ready-made Open WebUI setup.

## Installation

Rawi is a **v0.1.0 pre-release**, on PyPI as **[`rawi-speech`](https://pypi.org/project/rawi-speech/)**
(the command is still `rawi`). You need Python 3.11, and optionally
[ffmpeg](https://ffmpeg.org/) for mp3/opus/aac.



### Option A: uv

```bash
brew install uv ffmpeg                                # macOS
# curl -LsSf https://astral.sh/uv/install.sh | sh     # Linux (and apt-get install ffmpeg)
# winget install --id=astral-sh.uv -e                 # Windows (and Gyan.FFmpeg)
uv tool install rawi-speech
rawi version
```

If `rawi` isn't found, run `uv tool update-shell` and open a new terminal.

### Option B: pip

```bash
mkdir rawi-app && cd rawi-app
python3.11 -m venv .venv                      # Windows: py -3.11 -m venv .venv
source .venv/bin/activate                     # Windows: .venv\Scripts\Activate.ps1
pip install rawi-speech
rawi version
```

`requirements.txt` holds a single line, `rawi-speech==0.1.0`. Activate the environment again in
every new terminal. [Step-by-step version](https://omarsalah26.github.io/RAWI-docs/getting-started/installation/#pip-a-virtual-environment-and-requirementstxt)
(Windows details, updating, uninstalling).
### Extras for heavier models

Bigger, more accurate models need an extra, which pulls in PyTorch. Add it in brackets:
`rawi-speech[qwen]==0.1.0` in `requirements.txt`, or
`uv tool install --force "rawi-speech[qwen]"`.
Simpler still: `rawi pull <model>` notices a missing extra and offers to install it.

<details>
<summary><b>All extras</b></summary>

| Extra | Unlocks | Notes |
| --- | --- | --- |
| `qwen` | `qwen3-asr` | |
| `sirocco` | `sirocco-asr` | Non-commercial |
| `qwencleo` | `qwencleo-asr` | Not with `qwen`, `cohere`, `sirocco`, `omnivoice`, `mlx` |
| `nemo` | `egytalk-asr` | Not with `mlx` |
| `aura` | `egytalk-aura` | Not with `qwencleo`, `chatterbox`. About 16 GB, GPU recommended |
| `cohere` | `cohere-ar`, `cohere-transcribe-2`, `cohere-transcribe-2-nano` | `cohere-ar` is gated: accept the terms and set `HF_TOKEN`. `cohere-transcribe-2` and its nano need transformers 5.27+ |
| `chatterbox` | `chatterbox-ar`, `lahgtna`, `lahgtna-v0` | Must be the only extra in its environment |
| `voxcpm` | `voxcpm2`, `masry-speech` | GPU recommended. `masry-speech` is gated: accept the terms and set `HF_TOKEN` |
| `f5` | `silma-tts`, `habibi-*`, `arabic-f5` | Some voices non-commercial |
| `kokoro` | `nabra` | Uses espeak-ng (GPL-3.0) |
| `xtts` | `xtts-v2`, `fasih` | Non-commercial |
| `speecht5` | `speecht5-ar` | Non-commercial |
| `omnivoice` | `omnivoice` | Non-commercial |
| `mlx` | `voxtral-tts`, `higgs-tts-3`, `fish-s2-pro` | Apple Silicon only |
| `all` | `qwen` + `cohere` + `sirocco` | |

`qwencleo` and `nemo` (`qwencleo-asr`, `egytalk-asr`) arrive with the next release after 0.1.0, and `aura` (`egytalk-aura`) with the next release after 0.1.2. More in the [installation guide](https://omarsalah26.github.io/RAWI-docs/getting-started/installation/#optional-extras).

</details>

## Quick start

```bash
rawi pull tiny-voca-ar
rawi run tiny-voca-ar "مرحبًا بكم في راوي" -o hello.wav --play   # speak
rawi run whisper-turbo hello.wav                                 # transcribe
rawi serve                                                       # API at http://127.0.0.1:11435/v1
```

See the models:

```bash
rawi models            # every model you can download (* = default, ✓ = downloaded)
rawi models -t tts     # only voices (tts) or only transcription (stt)
rawi list              # the models you already have
rawi show <model>      # details and voice names
```

Other commands: `rawi rm <model>`, `rawi ps`, `rawi --help`. If you skip `rawi pull`, `rawi run`
offers to download the model. Every command is explained in [docs/CLI.md](docs/CLI.md).

## Models

43 models: 29 for speech synthesis and 14 for transcription. ★ marks the default.

| Model | Task | Size | Notes |
| --- | --- | --- | --- |
| `tiny-voca-ar` ★ | TTS | 115 MB | Small, fast MSA voice on the CPU |
| `tiny-voca-ar-v2` | TTS | 110 MB | Eight MSA voices: assistant, news, story, promo |
| `tiny-voca-saudi` | TTS | 110 MB | Saudi (Gulf) voice |
| `tiny-voca-arz-en` | TTS | 160 MB | Egyptian Arabic with English words, two voices; `rawi pull` compiles its phonemizer (needs CMake) |
| `masry-speech` | TTS | 5 GB | Egyptian Arabic with English words, 48 kHz, on VoxCPM 2; gated, GPU recommended (extra `voxcpm`) |
| `lahgtna` | TTS | 3.2 GB | Arabic dialects in one model (extra `chatterbox`) |
| `tinyasr-ar` | STT | 34 MB | Telegram's TinyASR: Arabic and dialects, fast on the CPU, timestamps |
| `whisper-turbo` ★ | STT | 1.6 GB | Fast and accurate |
| `whisper-dialectal` | STT | 3.1 GB | Fine-tuned on 13 Arabic dialects |
| `cohere-ar` | STT | 4.1 GB | Best Arabic and dialect accuracy; gated (extra `cohere`) |
| `egytalk-asr` | STT | 460 MB | Small, fast Egyptian Arabic (extra `nemo`) |
| `cohere-transcribe-2` | STT | 4.3 GB | Among the most accurate open models for Arabic; ungated (extra `cohere`) |
| `cohere-transcribe-2-nano` | STT | 920 MB | Cohere Transcribe 2's small, fast sibling (0.5B); ungated (extra `cohere`) |
| `egytalk-aura` | STT | 16 GB | Egyptian Arabic with speaker turns, emotion and noise analysis (extra `aura`) |

All 43, with voices, licenses and hardware notes: the
[model catalog](https://omarsalah26.github.io/RAWI-docs/reference/models/) and the
[model hub](https://omarsalah26.github.io/RAWI-docs/hub/). `rawi show <model>` prints a model's license.

## Use it from your apps

Start `rawi serve`, then point any OpenAI SDK at it:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:11435/v1", api_key="unused")

client.audio.speech.create(
    model="tiny-voca-ar-v2", voice="nf2", input="إليكم موجز الأنباء"
).write_to_file("news.wav")

with open("news.wav", "rb") as f:
    print(client.audio.transcriptions.create(model="whisper-turbo", file=f).text)
```

**LiveKit voice agent.** Use Rawi as the `stt` and `tts` of
[LiveKit Agents](https://docs.livekit.io/agents/) through its OpenAI plugin
(`pip install "livekit-agents[openai,silero]~=1.9"`):

```python
stt=openai.STT(
    model="whisper-turbo",
    language="ar",
    base_url="http://127.0.0.1:11435/v1",
    api_key="rawi",  # Rawi needs no key; the OpenAI client just needs a value
),
tts=openai.TTS(
    model="tiny-voca-ar",
    voice="default",
    base_url="http://127.0.0.1:11435/v1",
    api_key="rawi",
    response_format="pcm",  # raw audio: no mp3 encoding/decoding, smallest delay
),
```

| Guide | |
| --- | --- |
| [LiveKit voice agent](https://omarsalah26.github.io/RAWI-docs/guides/livekit/) | Complete `agent.py`, local LLM with Ollama, tips |
| [Open WebUI](https://omarsalah26.github.io/RAWI-docs/guides/open-webui/) | Voice input and output in Open WebUI |
| [OpenAI SDKs, curl, JavaScript](https://omarsalah26.github.io/RAWI-docs/guides/clients/) | Model names and differences from OpenAI |
| [HTTP API](https://github.com/OmarSalah26/RAWI/blob/main/docs/API.md) | Every route, field, streaming and error code |
| [Configuration](https://omarsalah26.github.io/RAWI-docs/reference/configuration/) | `RAWI_API_KEY`, `RAWI_KEEP_ALIVE`, default models and more |

## Docker

```bash
docker build -f docker/Dockerfile -t rawi .
docker run -d --name rawi -p 11435:11435 -v rawi-data:/data rawi
docker compose -f docker/docker-compose.yml --profile webui up -d   # Rawi + Open WebUI on :3000
```

Images `ghcr.io/omarsalah26/rawi:latest` and `:cohere` (amd64, arm64) are published on each
release. See the [Docker guide](https://omarsalah26.github.io/RAWI-docs/guides/docker/).

## Documentation

The [documentation website](https://omarsalah26.github.io/RAWI-docs/) has the full guides and
reference. In this repository: [CLI](https://github.com/OmarSalah26/RAWI/blob/main/docs/CLI.md) ·
[INSTALL](https://github.com/OmarSalah26/RAWI/blob/main/docs/INSTALL.md) ·
[API](https://github.com/OmarSalah26/RAWI/blob/main/docs/API.md) ·
[Adding a model](https://github.com/OmarSalah26/RAWI/blob/main/docs/MODELS.md) ·
[Architecture](https://github.com/OmarSalah26/RAWI/blob/main/docs/ARCHITECTURE.md) ·
[Changelog](https://github.com/OmarSalah26/RAWI/blob/main/CHANGELOG.md).

## Development

```bash
git clone https://github.com/OmarSalah26/RAWI && cd RAWI
uv sync --extra dev
uv run pytest -m "not slow"
uv run ruff check . && uv run ruff format --check . && uv run mypy src/rawi
```

## Synthetic voice disclosure

Audio produced by Rawi's text-to-speech models is synthetic. Please tell listeners when audio
they hear was generated, and don't use it to impersonate anyone. API responses carry the header
`X-Rawi-Synthetic: true`.

## License

Apache-2.0, see [LICENSE](https://github.com/OmarSalah26/RAWI/blob/main/LICENSE). Model weights
keep their own licenses; see [NOTICE](https://github.com/OmarSalah26/RAWI/blob/main/NOTICE).

---

<div dir="rtl">

## راوي بالعربية

**شغّل نماذج الكلام العربية على جهازك.** راوي أداة لتحويل النص العربي إلى كلام وتحويل الكلام إلى
نص، تعمل على طريقة Ollama: نزّل نموذجًا بالأمر `rawi pull`، وشغّله بالأمر `rawi run`، أو شغّل
خادمًا متوافقًا مع واجهة OpenAI بالأمر `rawi serve`. كل شيء يعمل محليًا ولا يغادر أي نص أو صوت جهازك.

> **الحالة:** إصدار تجريبي مبكر (0.1.0)، منشور على PyPI باسم `rawi-speech`.

### التثبيت باستخدام pip وبيئة افتراضية وملف requirements.txt

تحتاج إلى **Python 3.11**:

```bash
mkdir rawi-app && cd rawi-app
python3.11 -m venv .venv                      # Windows: py -3.11 -m venv .venv
source .venv/bin/activate                     # Windows: .venv\Scripts\Activate.ps1
echo "rawi-speech==0.1.0" > requirements.txt
pip install -r requirements.txt
```

فعّل البيئة في كل طرفية جديدة. للنماذج الأثقل اكتب اسم الإضافة بين قوسين في الملف، مثل
`rawi-speech[qwen]==0.1.0`، ثم أعد تنفيذ `pip install -r requirements.txt`.

### جرّبه

```bash
rawi pull tiny-voca-ar
rawi run tiny-voca-ar "مرحبًا بكم في راوي" -o hello.wav
rawi run whisper-turbo hello.wav
rawi serve
```

قائمة النماذج الكاملة والدليل بالعربية في [موقع التوثيق](https://omarsalah26.github.io/RAWI-docs/ar/)
و[صفحة النماذج](https://omarsalah26.github.io/RAWI-docs/ar/models/).

### تنبيه الصوت الاصطناعي

الصوت الناتج عن نماذج تحويل النص إلى كلام في راوي صوت اصطناعي. يُرجى إخبار المستمعين بذلك، وعدم
استخدامه لانتحال شخصية أحد. تحمل كل استجابة من الخادم الترويسة `X-Rawi-Synthetic: true`.

</div>
