# Installation

Rawi runs natively on **macOS** (Apple Silicon or Intel), **Windows** and **Linux**, or anywhere
Docker runs.
Models are not bundled: `rawi pull` downloads them on demand into `~/.rawi` (change this with
[`RAWI_HOME`](../reference/configuration.md)).

!!! info "On PyPI as `rawi-speech`"
    Rawi 0.1.0 is on PyPI as [`rawi-speech`](https://pypi.org/project/rawi-speech/): see
    [pip, a virtual environment and requirements.txt](#pip-a-virtual-environment-and-requirementstxt).
    The uv and pipx commands below install the latest `main` from GitHub.

## Requirements

| | Minimum | Notes |
| --- | --- | --- |
| Python | 3.10 (3.11 recommended) | `uv` downloads a suitable Python for you |
| Disk | ~150 MB for the base install | plus the models you pull, 110 MB to 4 GB each |
| Memory | 2 GB free | 8 GB or more for `whisper-large-v3`, `whisper-dialectal`, `qwen3-asr`, `sirocco-asr`, `cohere-ar` |
| ffmpeg | optional, recommended | needed for mp3/opus/aac output and to decode mp3, m4a, webm uploads |

## macOS

=== "uv (recommended)"

    ```bash
    # 1. Tools: uv (Python package manager) and ffmpeg (audio formats)
    brew install uv ffmpeg
    #    no Homebrew? curl -LsSf https://astral.sh/uv/install.sh | sh

    # 2. Rawi
    uv tool install "rawi-speech @ git+https://github.com/OmarSalah26/RAWI"

    # 3. Check it works
    rawi version
    ```

=== "pipx"

    ```bash
    brew install pipx ffmpeg
    pipx ensurepath
    pipx install "git+https://github.com/OmarSalah26/RAWI"
    rawi version
    ```

=== "pip in a virtualenv"

    ```bash
    brew install ffmpeg
    python3 -m venv ~/.venvs/rawi
    source ~/.venvs/rawi/bin/activate
    pip install "rawi-speech @ git+https://github.com/OmarSalah26/RAWI"
    rawi version
    ```

`uv tool install` puts the `rawi` command on your `PATH` (in `~/.local/bin`). If your shell
can't find it, run `uv tool update-shell` and open a new terminal.

On Apple Silicon, the Cohere and Qwen3 models use the Apple GPU (MPS) when available. Whisper and
the TTS models run on the CPU, which is already fast on M-series chips.

## Linux

The same commands work; install ffmpeg with your package manager:

```bash
sudo apt-get install ffmpeg          # Debian / Ubuntu
# sudo dnf install ffmpeg            # Fedora (RPM Fusion)
curl -LsSf https://astral.sh/uv/install.sh | sh
uv tool install "rawi-speech @ git+https://github.com/OmarSalah26/RAWI"
```

## Windows

Windows installs the same way as macOS: install uv and ffmpeg, then Rawi. In **PowerShell**:

=== "uv (recommended)"

    ```powershell
    # 1. Tools: uv, ffmpeg, and Git (uv needs Git to install from GitHub)
    winget install --id=astral-sh.uv -e
    winget install --id=Gyan.FFmpeg -e
    winget install --id=Git.Git -e
    #    no winget? powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

    # 2. Close and reopen PowerShell, then install Rawi
    uv tool install "rawi-speech @ git+https://github.com/OmarSalah26/RAWI"

    # 3. Check it works
    rawi version
    ```

=== "pipx"

    ```powershell
    winget install --id=Gyan.FFmpeg -e
    winget install --id=Git.Git -e
    py -m pip install --user pipx
    py -m pipx ensurepath
    # close and reopen PowerShell
    pipx install "git+https://github.com/OmarSalah26/RAWI"
    rawi version
    ```

Models go in `%USERPROFILE%\.rawi`. `--play` only works on macOS, so play a result with
`start hello.wav`. In PowerShell, call `curl.exe` rather than `curl` (an alias for
`Invoke-WebRequest`) when you try the API examples. [Docker](../guides/docker.md) and WSL 2 with
the Linux instructions work too.

## Docker

```bash
docker build -f docker/Dockerfile -t rawi .        # from a clone of the repository
docker run -d --name rawi -p 11435:11435 -v rawi-data:/data rawi
docker exec rawi rawi pull tiny-voca-ar
```

Prebuilt images (`ghcr.io/omarsalah26/rawi:latest` and `:cohere`) are published when a release
is tagged. See the [Docker guide](../guides/docker.md) for Compose, Open WebUI, and the Cohere
image.

## pip, a virtual environment and requirements.txt

Plain Python, no extra tools. Rawi goes into a **virtual environment** (a private folder of Python
packages, so nothing touches your system Python), and the version is written in a
**`requirements.txt`** file, so you can reinstall or share the same setup later. You need
**Python 3.11** ([python.org/downloads](https://www.python.org/downloads/)).

**1. Make a folder and go into it**

```bash
mkdir rawi-app
cd rawi-app
```

**2. Create the virtual environment** (once)

| macOS / Linux | Windows (PowerShell) |
| --- | --- |
| `python3.11 -m venv .venv` | `py -3.11 -m venv .venv` |

**3. Activate it** (in every new terminal)

| macOS / Linux | Windows (PowerShell) | Windows (Command Prompt) |
| --- | --- | --- |
| `source .venv/bin/activate` | `.venv\Scripts\Activate.ps1` | `.venv\Scripts\activate.bat` |

Your prompt now starts with `(.venv)`. If PowerShell refuses to run the script, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again.

**4. Create `requirements.txt`** with this line:

```text
rawi-speech==0.1.0
```

From the terminal: `echo "rawi-speech==0.1.0" > requirements.txt` (macOS / Linux) or
`Set-Content requirements.txt "rawi-speech==0.1.0"` (PowerShell).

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

| To | Do this |
| --- | --- |
| Add an extra | Write it in brackets, `rawi-speech[qwen]==0.1.0` (several: `rawi-speech[qwen,f5]==0.1.0`), and run `pip install -r requirements.txt` again. `qwencleo` and `nemo` come with the next release. |
| Update | Change the version in `requirements.txt` and run `pip install -r requirements.txt` |
| Leave the environment | `deactivate` |
| Uninstall | Delete the `.venv` folder (models stay in `~/.rawi`) |

## Optional extras

The base install runs these models with no PyTorch: `tiny-voca-ar`, `tiny-voca-ar-v2`,
`tiny-voca-saudi`, `tiny-voca-ar-en`, `supertonic-3` and every Whisper model. The other models
need an extra set of dependencies that includes PyTorch (roughly 1 to 3 GB each):

| Extra | Unlocks | Install |
| --- | --- | --- |
| `qwen` | `qwen3-asr` | `uv tool install --force "rawi-speech[qwen] @ git+https://github.com/OmarSalah26/RAWI"` |
| `sirocco` | `sirocco-asr` (non-commercial) | `uv tool install --force "rawi-speech[sirocco] @ git+https://github.com/OmarSalah26/RAWI"` |
| `qwencleo` | `qwencleo-asr` (pins transformers 4.57, so not with `qwen`, `cohere`, `sirocco`, `omnivoice`, `mlx`) | `uv tool install --force "rawi-speech[qwencleo] @ git+https://github.com/OmarSalah26/RAWI"` |
| `nemo` | `egytalk-asr` (NVIDIA NeMo; not with `mlx`) | `uv tool install --force "rawi-speech[nemo] @ git+https://github.com/OmarSalah26/RAWI"` |
| `cohere` | `cohere-ar` (gated, also needs `HF_TOKEN`) | `uv tool install --force "rawi-speech[cohere] @ git+https://github.com/OmarSalah26/RAWI"` |
| `f5` | `silma-tts`, `habibi-msa`, `habibi-egy`, `habibi-irq`, `habibi-mar`, `habibi-alg`, and the non-commercial `habibi`, `habibi-sau`, `habibi-uae`, `arabic-f5` | `uv tool install --force "rawi-speech[f5] @ git+https://github.com/OmarSalah26/RAWI"` |
| `kokoro` | `nabra` (bundles espeak-ng, GPL-3.0) | `uv tool install --force "rawi-speech[kokoro] @ git+https://github.com/OmarSalah26/RAWI"` |
| `voxcpm` | `voxcpm2` | `uv tool install --force "rawi-speech[voxcpm] @ git+https://github.com/OmarSalah26/RAWI"` |
| `chatterbox` | `chatterbox-ar`, `lahgtna`, `lahgtna-v0` | see below: install it on its own |
| `xtts` | `xtts-v2`, `fasih` (non-commercial) | `uv tool install --force "rawi-speech[xtts] @ git+https://github.com/OmarSalah26/RAWI"` |
| `speecht5` | `speecht5-ar` (non-commercial) | `uv tool install --force "rawi-speech[speecht5] @ git+https://github.com/OmarSalah26/RAWI"` |
| `omnivoice` | `omnivoice` (non-commercial) | `uv tool install --force "rawi-speech[omnivoice] @ git+https://github.com/OmarSalah26/RAWI"` |
| `mlx` | `voxtral-tts`, `higgs-tts-3`, `fish-s2-pro` (Mac with Apple Silicon only) | `uv tool install --force "rawi-speech[mlx] @ git+https://github.com/OmarSalah26/RAWI"` |
| `all` | `cohere` + `qwen` | `uv tool install --force "rawi-speech[all] @ git+https://github.com/OmarSalah26/RAWI"` |

Combine extras with commas, for example `"rawi-speech[qwen,f5,kokoro] @ git+https://github.com/OmarSalah26/RAWI"`. With pip or pipx the
same names work: `pipx install "rawi-speech[f5] @ git+https://github.com/OmarSalah26/RAWI"`.

If you try a model whose extra is missing, Rawi stops and prints the exact install command.

!!! note "Extras that can't be combined"
    `chatterbox` can't share an install with any other extra (see below), and `mlx` can't be
    combined with `f5` or `voxcpm`. Everything else mixes freely.

### Chatterbox in its own environment

`rawi[chatterbox]` pins its own versions of PyTorch and Transformers, so it can't be installed
together with any other extra. Run it in a separate environment; it shares your downloaded models
because both use the same `~/.rawi`:

```bash
# one-off runs, no install needed
uvx --from "rawi-speech[chatterbox] @ git+https://github.com/OmarSalah26/RAWI" rawi run chatterbox-ar "مرحبا بكم" -o hi.wav -y

# or a dedicated virtualenv with its own `rawi serve`
uv venv ~/.venvs/rawi-chatterbox
uv pip install --python ~/.venvs/rawi-chatterbox "rawi-speech[chatterbox] @ git+https://github.com/OmarSalah26/RAWI"
~/.venvs/rawi-chatterbox/bin/rawi serve --port 11436
```

### Gated models and `HF_TOKEN`

`cohere-ar` is gated on Hugging Face: you must accept its terms before you can download it.

1. Sign in at [huggingface.co](https://huggingface.co) and open
   [CohereLabs/cohere-transcribe-arabic-07-2026](https://huggingface.co/CohereLabs/cohere-transcribe-arabic-07-2026).
   Accept the terms.
2. Create a read token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).
3. Make it available to Rawi:

    ```bash
    export HF_TOKEN=hf_...            # add to ~/.zshrc or ~/.bashrc to keep it
    rawi pull cohere-ar
    ```

The token is only used to download. Transcription itself runs offline.

## Upgrading and uninstalling

```bash
uv tool upgrade rawi-speech                 # or: uv tool install --force "rawi-speech @ git+https://github.com/OmarSalah26/RAWI"
uv tool uninstall rawi-speech               # or: pipx uninstall rawi-speech
rm -rf ~/.rawi                       # also delete downloaded models and settings
```

## Next steps

- [Quick start](quickstart.md): speak and transcribe your first Arabic sentence.
- [Model catalog](../reference/models.md): pick the right model for your machine.
