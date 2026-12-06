# Installation

Rawi runs natively on **macOS** (Apple Silicon or Intel), **Windows** and **Linux**, or anywhere
Docker runs.
Models are not bundled: `rawi pull` downloads them on demand into `~/.rawi` (change this with
[`RAWI_HOME`](../reference/configuration.md)).

!!! info "On PyPI as `rawi-speech`"
    Rawi is published on [PyPI](https://pypi.org/project/rawi-speech/) as **`rawi-speech`**. That
    name is only used to install it; the command is `rawi` and the project is Rawi. It's an early
    release (v0.1.0), so options may still grow.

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

    # 2. Rawi (from PyPI)
    uv tool install rawi-speech

    # 3. Check it works
    rawi version
    ```

=== "pipx"

    ```bash
    brew install pipx ffmpeg
    pipx ensurepath
    pipx install rawi-speech
    rawi version
    ```

=== "pip"

    ```bash
    brew install python@3.11 ffmpeg
    python3.11 -m venv ~/.venvs/rawi
    source ~/.venvs/rawi/bin/activate
    pip install rawi-speech
    rawi version
    ```

    Step by step, with all options: [Install with pip](#install-with-pip-and-a-virtual-environment).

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
uv tool install rawi-speech
```

## Windows

Windows installs the same way as macOS: install uv and ffmpeg, then Rawi. In **PowerShell**:

=== "uv (recommended)"

    ```powershell
    # 1. Tools: uv (Python package manager) and ffmpeg (audio formats)
    winget install --id=astral-sh.uv -e
    winget install --id=Gyan.FFmpeg -e
    #    no winget? powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

    # 2. Close and reopen PowerShell, then install Rawi
    uv tool install rawi-speech

    # 3. Check it works
    rawi version
    ```

=== "pipx"

    ```powershell
    winget install --id=Gyan.FFmpeg -e
    py -m pip install --user pipx
    py -m pipx ensurepath
    # close and reopen PowerShell
    pipx install rawi-speech
    rawi version
    ```

Models go in `%USERPROFILE%\.rawi`. `--play` only works on macOS, so play a result with
`start hello.wav`. In PowerShell, call `curl.exe` rather than `curl` (an alias for
`Invoke-WebRequest`) when you try the API examples. [Docker](../guides/docker.md) and WSL 2 with
the Linux instructions work too.

## Install with pip and a virtual environment

Use this if you already work with pip. A **virtual environment** ("venv") is a private folder that
holds Rawi and all of its dependencies, so they never clash with other Python projects or with the
Python that came with your system.

### 1. Python 3.10 or newer

Rawi needs **Python 3.10 or newer**; **3.11** is the version CI tests and the safest choice. Check
what you have:

=== "macOS / Linux"

    ```bash
    python3 --version
    ```

=== "Windows"

    ```powershell
    py --list          # lists every installed Python version
    ```

If it's missing or older than 3.10, install 3.11:

| OS | Command |
| --- | --- |
| macOS | `brew install python@3.11` |
| Windows | `winget install --id=Python.Python.3.11 -e`, then reopen PowerShell |
| Debian / Ubuntu | `sudo apt-get install -y python3 python3-venv` (Ubuntu 22.04 and newer ship 3.10 or newer) |
| Fedora | `sudo dnf install python3.11` |

Install ffmpeg too (`brew install ffmpeg`, `winget install --id=Gyan.FFmpeg -e`, or
`sudo apt-get install ffmpeg`). It isn't a Python package, so pip can't install it.

### 2. Create and activate the environment

=== "macOS / Linux"

    ```bash
    python3.11 -m venv ~/.venvs/rawi      # or python3 -m venv ~/.venvs/rawi
    source ~/.venvs/rawi/bin/activate
    ```

=== "Windows (PowerShell)"

    ```powershell
    py -3.11 -m venv $HOME\.venvs\rawi
    & $HOME\.venvs\rawi\Scripts\Activate.ps1
    ```

    If PowerShell says running scripts is disabled, allow it for your user once and try again:
    `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

Your prompt now starts with `(rawi)`: `python` and `pip` point inside the environment.

### 3. Install Rawi and its dependencies

```bash
python -m pip install --upgrade pip
pip install rawi-speech
rawi version
```

pip reads Rawi's dependency list and installs everything it needs into the environment: NumPy,
ONNX Runtime, faster-whisper, FastAPI, Uvicorn, soundfile and the rest (about 150 MB, no PyTorch).
For a heavier model, add its extra (it pulls in PyTorch, 1 to 3 GB):

```bash
pip install "rawi-speech[qwen]"            # or [cohere], [f5], [kokoro] ... see Optional extras
pip install "rawi-speech[qwen,f5]"         # several at once
```

### 4. Use it every day

- **Each new terminal:** activate the environment again (the `activate` line from step 2), then
  run `rawi`.
- **Without activating:** call the command by its full path, `~/.venvs/rawi/bin/rawi`
  (Windows: `$HOME\.venvs\rawi\Scripts\rawi.exe`).
- **Leave the environment:** `deactivate`.

| Task | Command (inside the environment) |
| --- | --- |
| Update Rawi | `pip install --upgrade rawi-speech` |
| See what's installed | `pip show rawi-speech` and `pip list` |
| Remove Rawi | `deactivate`, then delete the `~/.venvs/rawi` folder |
| Remove downloaded models | delete `~/.rawi` (Windows: `%USERPROFILE%\.rawi`) |

!!! tip "Prefer a single command?"
    `uv tool install rawi-speech` (or `pipx install rawi-speech`) creates and manages a virtual
    environment for you and puts `rawi` on your `PATH`, so you never have to activate anything.

## Docker

```bash
docker build -f docker/Dockerfile -t rawi .        # from a clone of the repository
docker run -d --name rawi -p 11435:11435 -v rawi-data:/data rawi
docker exec rawi rawi pull tiny-voca-ar
```

Prebuilt images (`ghcr.io/omarsalah26/rawi:latest` and `:cohere`) are published when a release
is tagged. See the [Docker guide](../guides/docker.md) for Compose, Open WebUI, and the Cohere
image.

## Optional extras

The base install runs these models with no PyTorch: `tiny-voca-ar`, `tiny-voca-ar-v2`,
`tiny-voca-saudi`, `tiny-voca-ar-en`, `supertonic-3` and every Whisper model. The other models
need an extra set of dependencies that includes PyTorch (roughly 1 to 3 GB each):

| Extra | Unlocks | Install |
| --- | --- | --- |
| `qwen` | `qwen3-asr` | `uv tool install --force "rawi-speech[qwen]"` |
| `sirocco` | `sirocco-asr` (non-commercial) | `uv tool install --force "rawi-speech[sirocco]"` |
| `cohere` | `cohere-ar` (gated, also needs `HF_TOKEN`) | `uv tool install --force "rawi-speech[cohere]"` |
| `f5` | `silma-tts`, `habibi-msa`, `habibi-egy`, `habibi-irq`, `habibi-mar`, `habibi-alg`, and the non-commercial `habibi`, `habibi-sau`, `habibi-uae`, `arabic-f5` | `uv tool install --force "rawi-speech[f5]"` |
| `kokoro` | `nabra` (bundles espeak-ng, GPL-3.0) | `uv tool install --force "rawi-speech[kokoro]"` |
| `voxcpm` | `voxcpm2` | `uv tool install --force "rawi-speech[voxcpm]"` |
| `chatterbox` | `chatterbox-ar`, `lahgtna`, `lahgtna-v0` | see below: install it on its own |
| `xtts` | `xtts-v2`, `fasih` (non-commercial) | `uv tool install --force "rawi-speech[xtts]"` |
| `speecht5` | `speecht5-ar` (non-commercial) | `uv tool install --force "rawi-speech[speecht5]"` |
| `omnivoice` | `omnivoice` (non-commercial) | `uv tool install --force "rawi-speech[omnivoice]"` |
| `mlx` | `voxtral-tts`, `higgs-tts-3`, `fish-s2-pro` (Mac with Apple Silicon only) | `uv tool install --force "rawi-speech[mlx]"` |
| `all` | `cohere` + `qwen` | `uv tool install --force "rawi-speech[all]"` |

Combine extras with commas, for example `"rawi-speech[qwen,f5,kokoro]"`. With pip or pipx the
same names work: `pipx install "rawi-speech[f5]"`.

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
uvx --from "rawi-speech[chatterbox]" rawi run chatterbox-ar "مرحبا بكم" -o hi.wav -y

# or a dedicated virtualenv with its own `rawi serve`
uv venv ~/.venvs/rawi-chatterbox
uv pip install --python ~/.venvs/rawi-chatterbox "rawi-speech[chatterbox]"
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

## Development version

To try changes that aren't released yet, install straight from the `main` branch on GitHub. This
needs [Git](https://git-scm.com/downloads) (on Windows: `winget install --id=Git.Git -e`):

```bash
uv tool install --force "rawi-speech @ git+https://github.com/OmarSalah26/RAWI"
```

Add extras the same way, for example `"rawi-speech[qwen] @ git+https://github.com/OmarSalah26/RAWI"`.
Run `uv tool install --force rawi-speech` to go back to the latest release.

## Upgrading and uninstalling

```bash
uv tool upgrade rawi-speech      # or: pipx upgrade rawi-speech
uv tool uninstall rawi-speech    # or: pipx uninstall rawi-speech
rm -rf ~/.rawi                   # also delete downloaded models and settings
```

## Next steps

- [Quick start](quickstart.md): speak and transcribe your first Arabic sentence.
- [Model catalog](../reference/models.md): pick the right model for your machine.
