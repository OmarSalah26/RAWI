<div align="center">

<img src="https://raw.githubusercontent.com/OmarSalah26/RAWI/main/docs/assets/rawi-poster.svg" alt="Rawi (راوي): Arabic speech models running on your own machine. Text-to-speech and speech-to-text with an OpenAI-compatible API." width="100%">

<br>

[![CI](https://github.com/OmarSalah26/RAWI/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/OmarSalah26/RAWI/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-a8784f?style=flat)](https://github.com/OmarSalah26/RAWI/blob/main/LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-3a3a3c?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![Platforms](https://img.shields.io/badge/macOS%20%C2%B7%20Linux%20%C2%B7%20Windows%20%C2%B7%20Docker-3a3a3c?style=flat)](https://github.com/OmarSalah26/RAWI/blob/main/docs/INSTALL.md)
[![OpenAI-compatible](https://img.shields.io/badge/API-OpenAI--compatible-a8784f?style=flat)](https://github.com/OmarSalah26/RAWI/blob/main/docs/API.md)
[![Status](https://img.shields.io/badge/status-v0.1.0%20pre--release-87847f?style=flat)](https://github.com/OmarSalah26/RAWI/blob/main/CHANGELOG.md)

**[Installation](#installation)** · **[Quick start](#quick-start)** · **[Models](#models)** · **[API](#use-it-from-your-apps)** · **[Docs](https://omarsalah26.github.io/RAWI/docs/)** · **[Model hub](https://omarsalah26.github.io/RAWI/docs/hub/)** · **[العربية](#راوي-بالعربية)**

</div>

---

**Rawi** (راوي, *"the narrator"*) is an Ollama-style runtime for **Arabic text-to-speech (TTS)
and speech-to-text (STT)**. `rawi pull` a model, `rawi run` it from the terminal, or
`rawi serve` an **OpenAI-compatible API** that Open WebUI, the OpenAI SDKs and any other OpenAI
client can call by changing one URL.

> [!NOTE]
> Everything runs locally. No text or audio leaves your computer, and you don't need an account.

## Contents

- [Why Rawi](#why-rawi)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Models](#models)
- [Use it from your apps](#use-it-from-your-apps)
- [Docker](#docker)
- [How it works](#how-it-works)
- [Documentation](#documentation)
- [Development](#development)
- [Synthetic voice disclosure](#synthetic-voice-disclosure) · [License](#license)
- [راوي بالعربية](#راوي-بالعربية)

## Why Rawi

<table>
<tr>
<td width="50%" valign="top">

### 🗣️ Arabic first
Voices for Modern Standard Arabic, Saudi, Egyptian, Iraqi, Moroccan and other varieties, and
transcription that handles Gulf, Levantine, Maghrebi and more. Text is normalized, numbers are
spelled out, and missing tashkeel is added automatically.

</td>
<td width="50%" valign="top">

### 🔌 OpenAI-compatible
`/v1/audio/speech` and `/v1/audio/transcriptions`, including the `tts-1` and `whisper-1`
aliases, streaming (chunked or SSE), and OpenAI's error format. Point your existing client at
Rawi and it works.

</td>
</tr>
<tr>
<td valign="top">

### 🦙 Ollama-style workflow
`pull`, `run`, `list`, `ps`, `serve`. Models load on first use and unload after an idle timeout
(`keep_alive`), so your machine stays free when nothing is talking.

</td>
<td valign="top">

### 🪶 Light base install
Ten models (5 voices, 5 Whisper models) run on the CPU with ONNX Runtime or CTranslate2. There's
no PyTorch in the base install. Heavier, more accurate models are opt-in extras.

</td>
</tr>
<tr>
<td valign="top">

### 💻 macOS, Windows, Linux & Docker
Native on Apple Silicon and Intel Macs, Windows and Linux, plus multi-arch Docker images and
a ready-made Open WebUI setup with voice input and output.

</td>
<td valign="top">

### 📌 Reproducible
Every built-in model is pinned to an exact Hugging Face commit, so `rawi pull` gives you the
same weights tomorrow as today.

</td>
</tr>
</table>

## Installation

> [!IMPORTANT]
> Rawi is a **v0.1.0 pre-release**, published on PyPI as
> **[`rawi-speech`](https://pypi.org/project/rawi-speech/)**. The CLI and the OpenAI-compatible
> API work today; options may still grow.

There are two ways to install it:

- **uv** (Steps 1–4 below): one command installs the `rawi` CLI from the latest `main` on GitHub.
- **pip with a virtual environment and a `requirements.txt` file**: plain Python, no extra
  tools. See [Install with pip, a venv and requirements.txt](#install-with-pip-a-venv-and-requirementstxt).

### Requirements

| | |
| --- | --- |
| **OS** | macOS (Apple Silicon or Intel), Windows 10/11, or Linux. |
| **Python** | 3.11. You don't need to install it yourself: `uv` downloads a suitable Python when needed. |
| **uv** | Installs Rawi as an isolated command-line tool. [pipx](https://pipx.pypa.io/) works too. |
| **ffmpeg** *(optional)* | Adds mp3/opus/aac output and decoding of mp3, m4a and webm uploads. Without it you get wav, flac and pcm. |
| **Disk** | 115 MB for the smallest voice, 1.6 GB for the default speech-to-text model. Models go in `~/.rawi` (`%USERPROFILE%\.rawi` on Windows; set `RAWI_HOME` to change it). |

### Step 1: Install uv and ffmpeg

<details open>
<summary><b>macOS</b> (Homebrew)</summary>

```bash
brew install uv ffmpeg
```

</details>

<details>
<summary><b>Linux</b> (Debian / Ubuntu)</summary>

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
sudo apt-get update && sudo apt-get install -y ffmpeg
```

Other distributions: install `ffmpeg` with your package manager.

</details>

<details>
<summary><b>Windows</b> (PowerShell)</summary>

```powershell
winget install --id=astral-sh.uv -e
winget install --id=Gyan.FFmpeg -e
winget install --id=Git.Git -e        # uv needs Git to install from GitHub
```

Close and reopen PowerShell afterwards so the new commands are on your `PATH`. No winget? Install
uv with `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`.

</details>

### Step 2: Install Rawi

On PyPI the package is named `rawi-speech`; everything else, including the `rawi` command, is Rawi.

The same command on macOS, Windows and Linux:

```bash
uv tool install "rawi-speech @ git+https://github.com/OmarSalah26/RAWI"
```

<details>
<summary>Prefer pipx?</summary>

```bash
pipx install "git+https://github.com/OmarSalah26/RAWI"
```

</details>

### Step 3: Check the install

```bash
rawi version
rawi --help
```

If your shell says `rawi: command not found`, run `uv tool update-shell` and open a new terminal.

### Step 4: Download a model and try it

```bash
rawi pull tiny-voca-ar                                   # 115 MB Arabic voice
rawi run tiny-voca-ar "مرحبًا بكم في راوي" -o hello.wav --play
```

You should hear the sentence. `--play` works on macOS; on Windows run `start hello.wav`, and on
Linux open `hello.wav` in any player. That's it: continue with the [Quick start](#quick-start).

> [!TIP]
> On Windows, [WSL 2](https://learn.microsoft.com/windows/wsl/install) with the Linux steps, or
> [Docker Desktop](#docker), work too. In PowerShell, call `curl.exe` rather than `curl`, which
> is an alias for `Invoke-WebRequest`.

### Install with pip, a venv and requirements.txt

Use this if you prefer plain `pip`. Rawi goes into a **virtual environment** (a private folder
of Python packages, so nothing touches your system Python), and the version you want is written
in a **`requirements.txt`** file, so you can reinstall or share the exact same setup later.

You need **Python 3.11** ([python.org/downloads](https://www.python.org/downloads/)) and,
optionally, ffmpeg (see [Step 1](#step-1-install-uv-and-ffmpeg); you can skip uv).

**1. Make a folder for Rawi and open a terminal in it**

```bash
mkdir rawi-app
cd rawi-app
```

**2. Create the virtual environment**

| macOS / Linux | Windows (PowerShell) |
| --- | --- |
| `python3.11 -m venv .venv` | `py -3.11 -m venv .venv` |

This creates a `.venv` folder inside `rawi-app`. You only do this once.

**3. Activate it**

| macOS / Linux | Windows (PowerShell) | Windows (Command Prompt) |
| --- | --- | --- |
| `source .venv/bin/activate` | `.venv\Scripts\Activate.ps1` | `.venv\Scripts\activate.bat` |

Your prompt now starts with `(.venv)`. **Activate again every time you open a new terminal**
before using `rawi`. If PowerShell refuses to run the script, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again.

**4. Create `requirements.txt`**

Make a file named `requirements.txt` in the `rawi-app` folder with this line:

```text
rawi-speech==0.1.0
```

Or create it from the terminal:

| macOS / Linux | Windows (PowerShell) |
| --- | --- |
| `echo "rawi-speech==0.1.0" > requirements.txt` | `Set-Content requirements.txt "rawi-speech==0.1.0"` |

On PyPI the package is called `rawi-speech`; the command it installs is still `rawi`.

**5. Install**

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**6. Check it and try a model**

```bash
rawi version
rawi pull tiny-voca-ar
rawi run tiny-voca-ar "مرحبًا بكم في راوي" -o hello.wav
```

<details>
<summary><b>Heavier models (extras) with pip</b></summary>

Put the extra's name in square brackets in `requirements.txt`, then run
`pip install -r requirements.txt` again. For example, for `qwen3-asr`:

```text
rawi-speech[qwen]==0.1.0
```

Several extras go in one pair of brackets, separated by commas: `rawi-speech[qwen,f5]==0.1.0`.
The extras are listed under [Optional extras for heavier models](#optional-extras-for-heavier-models);
`chatterbox` must be the only extra in its environment. The `qwencleo` and `nemo` extras are
newer than 0.1.0 and arrive with the next release.

</details>

<details>
<summary><b>Update, leave or uninstall</b></summary>

| To | Do this |
| --- | --- |
| Update | Change the version in `requirements.txt` (for example `rawi-speech==0.1.1`) and run `pip install -r requirements.txt` |
| Leave the environment | `deactivate` |
| Uninstall | Delete the `.venv` folder (models stay in `~/.rawi`; delete that too to free the space) |

</details>

### Optional extras for heavier models

The base install covers the light models. The bigger, more accurate models each need an extra,
which pulls in PyTorch, so install only the ones you use. Re-run the install with `--force` and
the extra's name:

```bash
uv tool install --force "rawi-speech[qwen] @ git+https://github.com/OmarSalah26/RAWI"
```

Or let Rawi do it: `rawi pull qwen3-asr` (or `rawi run`) notices the missing extra, shows the
exact `uv pip install` command (pip if uv isn't installed) and runs it after you say yes
(`--yes` skips the question). It installs into the environment Rawi runs in, so a later
`uv tool install --force`, `uv tool upgrade` or `uv sync` can remove those packages again.

<details>
<summary><b>All extras</b> (click to expand)</summary>

| Extra | Unlocks | Notes |
| --- | --- | --- |
| `qwen` | `qwen3-asr` | |
| `sirocco` | `sirocco-asr` | Non-commercial |
| `qwencleo` | `qwencleo-asr` | Can't share an install with `qwen`, `cohere`, `sirocco`, `omnivoice`, `mlx` (pins transformers 4.57) |
| `nemo` | `egytalk-asr` | NVIDIA NeMo; can't share an install with `mlx` |
| `cohere` | `cohere-ar` | Gated: accept the model's terms and set `HF_TOKEN` |
| `chatterbox` | `chatterbox-ar`, `lahgtna`, `lahgtna-v0` | Can't share an install with the other extras |
| `voxcpm` | `voxcpm2` | GPU recommended |
| `f5` | `silma-tts`, `habibi-msa`, `habibi-egy`, `habibi-irq`, `habibi-mar`, `habibi-alg` | Also non-commercial `habibi`, `habibi-sau`, `habibi-uae`, `arabic-f5` |
| `kokoro` | `nabra` | Uses espeak-ng (GPL-3.0) |
| `xtts` | `xtts-v2`, `fasih` | Non-commercial |
| `speecht5` | `speecht5-ar` | Non-commercial |
| `omnivoice` | `omnivoice` | Non-commercial |
| `mlx` | `voxtral-tts`, `higgs-tts-3`, `fish-s2-pro` | Mac with Apple Silicon only |
| `all` | `qwen` + `cohere` + `sirocco` | |

For the gated Cohere model:

```bash
uv tool install --force "rawi-speech[cohere] @ git+https://github.com/OmarSalah26/RAWI"
export HF_TOKEN=hf_...          # https://huggingface.co/settings/tokens
rawi pull cohere-ar
```

PyTorch models use the Apple GPU (MPS) or CUDA when available and fall back to the CPU.

</details>

### Update or uninstall

```bash
uv tool install --force "rawi-speech @ git+https://github.com/OmarSalah26/RAWI"   # update to the latest main
uv tool uninstall rawi-speech                                                     # remove the CLI
rm -rf ~/.rawi                                                             # also delete downloaded models
```

On Windows, delete the models with `Remove-Item -Recurse -Force $HOME\.rawi` in PowerShell.

More options (Docker images, GPU notes, every environment variable) are in
[docs/INSTALL.md](https://github.com/OmarSalah26/RAWI/blob/main/docs/INSTALL.md).

## Quick start

```bash
# Speak
rawi pull tiny-voca-ar
rawi run tiny-voca-ar "مرحبًا بكم في راوي" -o hello.wav --play
rawi run tiny-voca-ar -f story.txt -o story.wav                  # long text from a file

# Transcribe
rawi pull whisper-turbo
rawi run whisper-turbo hello.wav
rawi run whisper-turbo call.mp3 --format json --language auto    # segments, detected language

# Serve the OpenAI-compatible API
rawi serve                                                       # http://127.0.0.1:11435/v1
```

| Command | What it does |
| --- | --- |
| `rawi models available` | Every model Rawi can run |
| `rawi list` | Models you've downloaded |
| `rawi show <model>` | Voices, license, size, and whether it's downloaded |
| `rawi ps` | Models loaded in the running server |
| `rawi rm <model>` | Delete a downloaded model |

If you skip `rawi pull`, `rawi run` offers to download the model (`-y` says yes).

## Models

35 models: 27 for speech synthesis and 8 for transcription. ★ marks the default for its task.

#### Text to speech: base install

| Model | Size | Notes |
| --- | --- | --- |
| `tiny-voca-ar` ★ | 115 MB | Small, fast MSA voice on the CPU (24 kHz) |
| `tiny-voca-ar-v2` | 110 MB | Eight MSA voices in four styles: assistant, news, story, promo |
| `tiny-voca-saudi` | 110 MB | Saudi (Gulf) male voice, reads without MSA case endings |
| `tiny-voca-ar-en` | 115 MB | MSA with English words mixed in (`اجتماع الـ team على Zoom`), male and female voices |
| `supertonic-3` | 400 MB | Ten preset voices (`M1`-`M5`, `F1`-`F5`), 44.1 kHz; OpenRAIL-M |

<details>
<summary><b>Text to speech: optional extras</b> (22 models)</summary>

| Model | Size | Notes | Extra |
| --- | --- | --- | --- |
| `nabra` | 415 MB | Nabra-82M, female MSA voice, fast on the CPU | `kokoro` |
| `silma-tts` | 2.8 GB | SILMA TTS v1 Small, Arabic and English, automatic tashkeel | `f5` |
| `habibi-msa`, `-egy`, `-irq`, `-mar`, `-alg` | 1.4 GB each | One variety each: MSA, Egyptian, Iraqi, Moroccan, Algerian | `f5` |
| `chatterbox-ar` | 3.2 GB | Chatterbox Multilingual V3: natural, expressive MSA (23 languages) | `chatterbox` |
| `lahgtna` | 3.2 GB | Arabic dialects in one model (Egypt, Gulf, Maghreb, Iraq, Levant, Sudan) | `chatterbox` |
| `lahgtna-v0` | 3.2 GB | First Lahgtna release, for comparison | `chatterbox` |
| `voxcpm2` | 5 GB | 2B, 48 kHz, voices designed from a description (GPU recommended) | `voxcpm` |
| `habibi` | 1.4 GB | Habibi Unified: MSA and six dialects, the voice picks the dialect. **Non-commercial** | `f5` |
| `habibi-sau`, `habibi-uae` | 1.4 GB each | Saudi (Najdi, Hijazi, Gulf voices) and Emirati. **Non-commercial** | `f5` |
| `arabic-f5` | 5.5 GB | Arabic F5-TTS v2, MSA with automatic tashkeel. **Non-commercial research** | `f5` |
| `fasih` | 2 GB | Professional male MSA voice (XTTS v2 fine-tune). **Non-commercial** | `xtts` |
| `xtts-v2` | 1.9 GB | Coqui XTTS v2, multilingual with built-in speakers. **Non-commercial** | `xtts` |
| `speecht5-ar` | 610 MB | SpeechT5 ClArTTS, Classical Arabic male voice, 16 kHz. **Non-commercial** | `speecht5` |
| `omnivoice` | 3.3 GB | 600+ languages, voice from a description. **Non-commercial** | `omnivoice` |
| `voxtral-tts`, `higgs-tts-3`, `fish-s2-pro` | 2.5-11 GB | Apple Silicon only, through mlx-audio. Mostly non-commercial | `mlx` |

</details>

#### Speech to text

| Model | Size | Notes | Extra |
| --- | --- | --- | --- |
| `whisper-turbo` ★ | 1.6 GB | Fast and accurate, ungated | |
| `whisper-small` | 490 MB | For low-memory machines | |
| `whisper-medium` | 1.5 GB | Between small and turbo | |
| `whisper-large-v3` | 3.1 GB | A bit more accurate than turbo on Arabic, slower | |
| `whisper-dialectal` | 3.1 GB | Fine-tuned on 13 Arabic dialects | |
| `qwen3-asr` | 4.1 GB | More accurate than Whisper on Arabic | `qwen` |
| `sirocco-asr` | 4.3 GB | Top of the Open Universal Arabic ASR Leaderboard (MSA and dialects, punctuated). **Non-commercial** | `sirocco` |
| `cohere-ar` | 4.1 GB | Best Arabic and dialect accuracy; gated | `cohere` |
| `qwencleo-asr` | 4.1 GB | Egyptian Arabic and Arabic-English code-switching; English words stay in Latin script | `qwencleo` |
| `egytalk-asr` | 460 MB | Small, fast Egyptian Arabic model (NeMo FastConformer) | `nemo` |

Licenses and sources are in [NOTICE](https://github.com/OmarSalah26/RAWI/blob/main/NOTICE), and `rawi show <model>` prints each model's
license. Browse the models on the [model hub](https://omarsalah26.github.io/RAWI/docs/hub/) or
add your own with [docs/MODELS.md](https://github.com/OmarSalah26/RAWI/blob/main/docs/MODELS.md).

## Use it from your apps

Start the server with `rawi serve`, then point any OpenAI SDK at it:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:11435/v1", api_key="unused")

client.audio.speech.create(
    model="tiny-voca-ar-v2", voice="nf2", input="إليكم موجز الأنباء"
).write_to_file("news.wav")

with open("news.wav", "rb") as f:
    print(client.audio.transcriptions.create(model="whisper-turbo", file=f).text)
```

Or curl:

```bash
curl http://127.0.0.1:11435/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"model": "tiny-voca-ar", "input": "السلام عليكم"}' -o salam.wav
curl http://127.0.0.1:11435/v1/audio/transcriptions -F file=@salam.wav -F model=whisper-turbo
```

| Setting | Default | Purpose |
| --- | --- | --- |
| `RAWI_DEFAULT_TTS` / `RAWI_DEFAULT_STT` | `tiny-voca-ar` / `whisper-turbo` | What OpenAI's `tts-1` and `whisper-1` map to |
| `RAWI_KEEP_ALIVE` | `5m` | How long an idle model stays loaded |
| `RAWI_API_KEY` | *(unset)* | Require `Authorization: Bearer <key>` |

The full API, with streaming, errors and the `/api` management routes, is in
[docs/API.md](https://github.com/OmarSalah26/RAWI/blob/main/docs/API.md).

<details>
<summary><b>Open WebUI setup</b></summary>

In **Admin Panel > Settings > Audio**, set both the Speech-to-Text and Text-to-Speech engines to
*OpenAI*, with API base URL `http://localhost:11435/v1` (from Docker:
`http://host.docker.internal:11435/v1`) and any API key. Use model `whisper-turbo` for STT, and
model `tiny-voca-ar` with voice `default` for TTS.

</details>

### LiveKit voice agent

[LiveKit Agents](https://docs.livekit.io/agents/) can use Rawi as the ears and the voice of a
real-time voice agent. Its OpenAI plugin talks to Rawi directly: point `base_url` at
`rawi serve`.

**1. Start Rawi with the two models**

```bash
rawi pull whisper-turbo
rawi pull tiny-voca-ar
rawi serve
```

**2. Install LiveKit Agents** (in another terminal)

```bash
pip install "livekit-agents[openai,silero]~=1.9"
```

**3. Plug Rawi in as the `stt` and `tts`** of the agent session:

```python
from livekit.plugins import openai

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

<details>
<summary><b>Complete agent</b> (<code>agent.py</code>)</summary>

```python
from livekit import agents
from livekit.agents import Agent, AgentSession
from livekit.plugins import openai, silero

RAWI = "http://127.0.0.1:11435/v1"


async def entrypoint(ctx: agents.JobContext):
    session = AgentSession(
        vad=silero.VAD.load(),  # detects when the user stops speaking
        stt=openai.STT(
            model="whisper-turbo",
            language="ar",
            base_url=RAWI,
            api_key="rawi",  # Rawi needs no key; the OpenAI client just needs a value
        ),
        llm=openai.LLM(model="gpt-4o-mini"),  # the "brain": not part of Rawi, see below
        tts=openai.TTS(
            model="tiny-voca-ar",
            voice="default",
            base_url=RAWI,
            api_key="rawi",
            response_format="pcm",  # raw audio: no mp3 encoding/decoding, smallest delay
        ),
    )
    await session.start(
        room=ctx.room,
        agent=Agent(instructions="أنت مساعد صوتي ودود. أجب بالعربية الفصحى وبجمل قصيرة."),
    )
    await ctx.connect()
    await session.generate_reply(instructions="رحّب بالمستخدم.")


if __name__ == "__main__":
    agents.cli.run_app(agents.WorkerOptions(entrypoint_fnc=entrypoint))
```

Run it:

```bash
python agent.py console    # talk to it in the terminal with your microphone
python agent.py dev        # join a LiveKit room (needs LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET)
```

</details>

Good to know:

- **The LLM is separate.** Rawi does speech only. The example uses OpenAI (`OPENAI_API_KEY`);
  to stay fully local, use Ollama instead:
  `llm=openai.LLM.with_ollama(model="qwen2.5", base_url="http://127.0.0.1:11434/v1")`.
- **`whisper-turbo` isn't a streaming STT**, so keep the `vad`: LiveKit cuts the audio at each
  pause and sends one phrase at a time to Rawi.
- **`pcm` is read as 24 kHz** unless you say otherwise. That matches `tiny-voca-ar` and most Rawi
  voices. For a voice with another rate (`rawi show <model>` lists it), pass it too, for example
  `openai.TTS(..., response_format="pcm", sample_rate=44100)`.
- **From Docker or another machine**, replace `127.0.0.1` with the Rawi host
  (`http://host.docker.internal:11435/v1` from a container) and start Rawi with
  `rawi serve --host 0.0.0.0`.

## Docker

```bash
docker build -f docker/Dockerfile -t rawi .
docker run -d --name rawi -p 11435:11435 -v rawi-data:/data rawi
docker exec rawi rawi pull tiny-voca-ar

# Or Rawi plus Open WebUI (http://localhost:3000), already wired for voice:
docker compose -f docker/docker-compose.yml --profile webui up -d
```

Images `ghcr.io/omarsalah26/rawi:latest` and `:cohere` are published for `linux/amd64` and
`linux/arm64` when a release is tagged. Details in [docs/INSTALL.md](https://github.com/OmarSalah26/RAWI/blob/main/docs/INSTALL.md#docker).

## How it works

```mermaid
flowchart LR
    A["Your app<br/>OpenAI SDK · curl · Open WebUI"] -->|"/v1/audio/*"| S["rawi serve<br/>FastAPI"]
    C["rawi run"] --> M
    S --> M["Model manager<br/>load on demand · keep_alive"]
    M --> T["TTS engines<br/>ONNX · PyTorch · MLX"]
    M --> R["STT engines<br/>faster-whisper · transformers"]
    T & R --> H[("~/.rawi<br/>pinned Hugging Face weights")]
```

Arabic text is normalized, numbers spelled out and tashkeel added before synthesis; long text
is split into sentences, and with `"stream": true` each piece is sent as soon as it's ready. See
[docs/ARCHITECTURE.md](https://github.com/OmarSalah26/RAWI/blob/main/docs/ARCHITECTURE.md) for the details.

## Documentation

| | |
| --- | --- |
| 📚 [Documentation website](https://omarsalah26.github.io/RAWI/docs/) | Full guides and reference (source in `website/`) |
| 🧰 [docs/INSTALL.md](https://github.com/OmarSalah26/RAWI/blob/main/docs/INSTALL.md) | macOS, Linux, Docker, extras |
| 🔌 [docs/API.md](https://github.com/OmarSalah26/RAWI/blob/main/docs/API.md) | HTTP API: every route, field and error code |
| ➕ [docs/MODELS.md](https://github.com/OmarSalah26/RAWI/blob/main/docs/MODELS.md) | Adding a model |
| 🏗️ [docs/ARCHITECTURE.md](https://github.com/OmarSalah26/RAWI/blob/main/docs/ARCHITECTURE.md) | How Rawi is built |
| 📝 [CHANGELOG.md](https://github.com/OmarSalah26/RAWI/blob/main/CHANGELOG.md) | What changed |

## Development

```bash
git clone https://github.com/OmarSalah26/RAWI && cd RAWI
uv sync --extra dev               # add --extra cohere / qwen / voxcpm / f5 / kokoro / chatterbox / xtts / speecht5 / omnivoice / mlx
uv run rawi --help
uv run pytest -m "not slow"       # fast tests; -m slow downloads real models
uv run ruff check . && uv run ruff format --check .
uv run mypy src/rawi
```

## Synthetic voice disclosure

Audio produced by Rawi's text-to-speech models is synthetic. Please tell listeners when audio
they hear was generated, and don't use it to impersonate anyone. API responses carry the header
`X-Rawi-Synthetic: true`.

## License

Apache-2.0. See [LICENSE](https://github.com/OmarSalah26/RAWI/blob/main/LICENSE). Model weights are downloaded from their publishers and keep
their own licenses; see [NOTICE](https://github.com/OmarSalah26/RAWI/blob/main/NOTICE) for model and code attributions.

---

<div dir="rtl">

## راوي بالعربية

**شغّل نماذج الكلام العربية على جهازك.** راوي أداة لتحويل النص العربي إلى كلام وتحويل الكلام إلى
نص، تعمل على طريقة Ollama: نزّل نموذجًا بالأمر `rawi pull`، وشغّله من الطرفية بالأمر `rawi run`،
أو شغّل خادمًا متوافقًا مع واجهة OpenAI بالأمر `rawi serve` لتستخدمه تطبيقات مثل Open WebUI.
كل شيء يعمل محليًا ولا يغادر أي نص أو صوت جهازك.

> **الحالة:** إصدار تجريبي مبكر (0.1.0)، منشور على PyPI باسم `rawi-speech`.

### التثبيت

**الخطوة 1: ثبّت uv و ffmpeg**

على macOS:

```bash
brew install uv ffmpeg
```

على Windows (في PowerShell، ثم أعد فتحه بعد التثبيت):

```powershell
winget install --id=astral-sh.uv -e
winget install --id=Gyan.FFmpeg -e
winget install --id=Git.Git -e
```

على Linux (Debian / Ubuntu):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
sudo apt-get install -y ffmpeg
```

**الخطوة 2: ثبّت راوي** (الأمر نفسه على كل الأنظمة)

```bash
uv tool install "rawi-speech @ git+https://github.com/OmarSalah26/RAWI"
```

**الخطوة 3: تحقّق من التثبيت**

```bash
rawi version
```

**الخطوة 4: نزّل نموذجًا وجرّبه**

```bash
rawi pull tiny-voca-ar
rawi run tiny-voca-ar "مرحبًا بكم في راوي" -o hello.wav
rawi run whisper-turbo hello.wav
rawi serve
```

النماذج الأثقل تحتاج إلى إضافة (extra)، مثل:
`uv tool install --force "rawi-speech[qwen] @ git+https://github.com/OmarSalah26/RAWI"`.
القائمة الكاملة في قسم [Installation](#installation).

### التثبيت باستخدام pip وبيئة افتراضية (venv) وملف requirements.txt

تحتاج إلى **Python 3.11**. نفّذ الخطوات التالية بالترتيب:

**1. أنشئ مجلدًا وادخل إليه**

```bash
mkdir rawi-app
cd rawi-app
```

**2. أنشئ البيئة الافتراضية** (مرة واحدة فقط)

- على macOS و Linux: `python3.11 -m venv .venv`
- على Windows: `py -3.11 -m venv .venv`

**3. فعّل البيئة** (في كل مرة تفتح فيها طرفية جديدة)

- على macOS و Linux: `source .venv/bin/activate`
- على Windows (PowerShell): `.venv\Scripts\Activate.ps1`

**4. أنشئ ملفًا باسم `requirements.txt`** يحتوي على هذا السطر:

```text
rawi-speech==0.1.0
```

**5. ثبّت راوي**

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**6. تحقّق وجرّب**

```bash
rawi version
rawi pull tiny-voca-ar
rawi run tiny-voca-ar "مرحبًا بكم في راوي" -o hello.wav
```

للنماذج الأثقل اكتب اسم الإضافة بين قوسين في الملف، مثل `rawi-speech[qwen]==0.1.0`، ثم أعد تنفيذ
`pip install -r requirements.txt`. للخروج من البيئة: `deactivate`.

### النماذج

| النموذج | المهمة | الحجم | ملاحظات |
| --- | --- | --- | --- |
| `tiny-voca-ar` ★ | نص إلى كلام | 115 MB | فصحى، صغير وسريع |
| `tiny-voca-ar-v2` | نص إلى كلام | 110 MB | ثمانية أصوات فصحى: مساعد، أخبار، قصص، إعلانات |
| `tiny-voca-saudi` | نص إلى كلام | 110 MB | صوت سعودي |
| `tiny-voca-ar-en` | نص إلى كلام | 115 MB | فصحى مع كلمات إنجليزية، صوتا رجل وامرأة |
| `supertonic-3` | نص إلى كلام | 400 MB | عشرة أصوات جاهزة بجودة 44.1 kHz |
| `chatterbox-ar` | نص إلى كلام | 3.2 GB | Chatterbox متعدد اللغات (V3)، يتطلب `rawi[chatterbox]` |
| `lahgtna` | نص إلى كلام | 3.2 GB | لهجتنا: لهجات عربية (مصرية، خليجية، مغاربية، عراقية، شامية، سودانية) |
| `lahgtna-v0` | نص إلى كلام | 3.2 GB | الإصدار الأول من لهجتنا |
| `voxcpm2` | نص إلى كلام | 5 GB | 48 kHz، يصمم الصوت من وصف نصي، يتطلب `rawi[voxcpm]` |
| `silma-tts` | نص إلى كلام | 2.8 GB | سلمى: عربي وإنجليزي مع تشكيل تلقائي، يتطلب `rawi[f5]` |
| `habibi-msa`، `-egy`، `-irq`، `-mar`، `-alg` | نص إلى كلام | 1.4 GB | حبيبي: فصحى، مصرية، عراقية، مغربية، جزائرية، يتطلب `rawi[f5]` |
| `nabra` | نص إلى كلام | 415 MB | نبرة: صوت نسائي فصيح وسريع، يتطلب `rawi[kokoro]` |
| `habibi`، `habibi-sau`، `habibi-uae` | نص إلى كلام | 1.4 GB | حبيبي: الموحد (كل اللهجات) والسعودي والإماراتي، يتطلب `rawi[f5]`، غير تجاري |
| `arabic-f5` | نص إلى كلام | 5.5 GB | Arabic F5-TTS v2 فصحى مع تشكيل تلقائي، يتطلب `rawi[f5]`، غير تجاري |
| `fasih`، `xtts-v2` | نص إلى كلام | 2 GB | فصيح (صوت رجالي فصيح) و XTTS v2، يتطلب `rawi[xtts]`، غير تجاري |
| `speecht5-ar` | نص إلى كلام | 610 MB | SpeechT5 للعربية الكلاسيكية، يتطلب `rawi[speecht5]`، غير تجاري |
| `omnivoice` | نص إلى كلام | 3.3 GB | OmniVoice يصمم الصوت من وصف، يتطلب `rawi[omnivoice]`، غير تجاري |
| `voxtral-tts`، `higgs-tts-3`، `fish-s2-pro` | نص إلى كلام | 2.5-11 GB | لأجهزة Mac بشريحة Apple فقط، يتطلب `rawi[mlx]` |
| `whisper-turbo` ★ | كلام إلى نص | 1.6 GB | سريع ودقيق، لا يحتاج إلى حساب |
| `whisper-small` | كلام إلى نص | 490 MB | للأجهزة محدودة الذاكرة |
| `whisper-medium` | كلام إلى نص | 1.5 GB | حل وسط بين الدقة والسرعة |
| `whisper-large-v3` | كلام إلى نص | 3.1 GB | أدق قليلًا من Turbo لكنه أبطأ |
| `whisper-dialectal` | كلام إلى نص | 3.1 GB | مدرَّب على 13 لهجة عربية |
| `qwen3-asr` | كلام إلى نص | 4.1 GB | أدق من Whisper في العربية، يتطلب `rawi[qwen]` |
| `sirocco-asr` | كلام إلى نص | 4.3 GB | أدق نموذج مفتوح للعربية ولهجاتها، يتطلب `rawi[sirocco]`، للاستخدام غير التجاري |
| `cohere-ar` | كلام إلى نص | 4.1 GB | الأدق في العربية ولهجاتها، يتطلب `rawi[cohere]` وقبول الشروط |
| `qwencleo-asr` | كلام إلى نص | 4.1 GB | للهجة المصرية والكلام المختلط عربي/إنجليزي، يتطلب `rawi[qwencleo]` |
| `egytalk-asr` | كلام إلى نص | 460 MB | نموذج صغير وسريع للهجة المصرية، يتطلب `rawi[nemo]` |

★ النموذج الافتراضي لمهمته. الدليل الكامل في
[موقع التوثيق](https://omarsalah26.github.io/RAWI/docs/ar/).

### تنبيه الصوت الاصطناعي

الصوت الناتج عن نماذج تحويل النص إلى كلام في راوي صوت اصطناعي. يُرجى إخبار المستمعين بذلك، وعدم
استخدامه لانتحال شخصية أحد. تحمل كل استجابة من الخادم الترويسة `X-Rawi-Synthetic: true`.

</div>
