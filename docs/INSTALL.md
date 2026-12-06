# Installing Rawi

Rawi runs natively on macOS, Windows and Linux (Python 3.11), or in Docker. Models are downloaded on
demand into `RAWI_HOME` (default `~/.rawi`), never bundled.

## macOS (Apple Silicon or Intel)

```bash
brew install ffmpeg          # needed for mp3/opus/aac output and for decoding most uploads
brew install uv              # or: curl -LsSf https://astral.sh/uv/install.sh | sh

# Rawi is not on PyPI yet; install the CLI straight from GitHub:
uv tool install "rawi-speech @ git+https://github.com/OmarSalah26/RAWI"
# or: pipx install "git+https://github.com/OmarSalah26/RAWI"

rawi pull tiny-voca-ar
rawi run tiny-voca-ar "مرحبًا بكم في راوي" -o hello.wav --play
rawi serve                   # http://127.0.0.1:11435/v1
```

Once Rawi is published to PyPI this becomes `uv tool install rawi-speech` (or `pipx install rawi-speech`).

**Cohere STT on a Mac.** The gated `cohere-ar` model needs the `cohere` extra and a Hugging Face
token with the model's terms accepted:

```bash
uv tool install "rawi-speech[cohere] @ git+https://github.com/OmarSalah26/RAWI"
export HF_TOKEN=hf_...       # https://huggingface.co/settings/tokens
rawi pull cohere-ar
rawi run cohere-ar hello.wav
```

It runs on the Apple GPU (MPS) when available and falls back to the CPU if a load or a smoke
inference fails there; `rawi ps` shows the device in use. Force the CPU with
`RAWI_DEVICE=cpu`. Whisper models always run on the CPU (CTranslate2 has no Metal backend).

**Arena TTS models (PyTorch).** Chatterbox, VoxCPM, SILMA/Habibi (F5-TTS) and Nabra (Kokoro)
each need their own extra. They pin different versions of torch and transformers, so install
`chatterbox` on its own (uv refuses to combine it with the others):

```bash
uv tool install --force "rawi-speech[f5] @ git+https://github.com/OmarSalah26/RAWI"       # silma-tts, habibi-*
uv tool install --force "rawi-speech[voxcpm] @ git+https://github.com/OmarSalah26/RAWI"   # voxcpm2
uv tool install --force "rawi-speech[kokoro] @ git+https://github.com/OmarSalah26/RAWI"   # nabra
uv tool install --force "rawi-speech[chatterbox] @ git+https://github.com/OmarSalah26/RAWI"  # chatterbox-ar, lahgtna*
```

They use the Apple GPU (MPS) or CUDA when available and fall back to the CPU. `voxcpm2` (2B) is
slow on a CPU. `nabra` uses espeak-ng, which is GPL-3.0 and installed with the `kokoro` extra.

**Non-commercial Arena models.** These weights may not be used commercially; `rawi show <model>`
gives each license. The `f5` extra also runs `habibi`, `habibi-sau`, `habibi-uae` (CC-BY-NC-SA)
and `arabic-f5` (fair non-commercial research license). The others need their own extra:

```bash
uv tool install --force "rawi-speech[xtts] @ git+https://github.com/OmarSalah26/RAWI"       # fasih, xtts-v2 (CPML)
uv tool install --force "rawi-speech[speecht5] @ git+https://github.com/OmarSalah26/RAWI"   # speecht5-ar (CC-BY-NC)
uv tool install --force "rawi-speech[omnivoice] @ git+https://github.com/OmarSalah26/RAWI"  # omnivoice (CC-BY-NC)
```

**Apple Silicon only.** `voxtral-tts` (CC-BY-NC), `higgs-tts-3` (Boson research license),
and `fish-s2-pro` (Fish Audio research license) run through
mlx-audio on a Mac with an M-series chip; they have no CPU path Rawi can use:

```bash
uv tool install --force "rawi-speech[mlx] @ git+https://github.com/OmarSalah26/RAWI"
```

## Linux

Same as macOS, with `sudo apt-get install ffmpeg` (Debian/Ubuntu) or your distribution's package.

## Windows

Same as macOS: install uv and ffmpeg, then Rawi. uv also needs Git to install from GitHub. In
PowerShell:

```powershell
winget install --id=astral-sh.uv -e
winget install --id=Gyan.FFmpeg -e
winget install --id=Git.Git -e
# close and reopen PowerShell so the new commands are on PATH
uv tool install "rawi-speech @ git+https://github.com/OmarSalah26/RAWI"
rawi version
```

No winget? Install uv with `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`.
Models go in `%USERPROFILE%\.rawi`. `--play` is macOS-only, so play results with `start hello.wav`,
and call `curl.exe` rather than PowerShell's `curl` alias. Docker and WSL 2 work too.

## Docker

The image runs `rawi serve` on port 11435 as a non-root user, with models in the `/data` volume.

```bash
# Build (until the first release is published to GHCR):
docker build -f docker/Dockerfile -t rawi .

docker run -d --name rawi -p 11435:11435 -v rawi-data:/data rawi
docker exec rawi rawi pull tiny-voca-ar
curl http://localhost:11435/v1/audio/speech -H 'Content-Type: application/json' \
     -d '{"model": "tiny-voca-ar", "input": "مرحبا بكم في راوي"}' -o hello.wav
```

Or with Compose (optionally with Open WebUI wired to Rawi for voice input and output):

```bash
docker compose -f docker/docker-compose.yml up -d
docker compose -f docker/docker-compose.yml exec rawi rawi pull tiny-voca-ar
docker compose -f docker/docker-compose.yml --profile webui up -d   # Open WebUI on :3000
```

Images:

| Tag | Contents |
| --- | --- |
| `ghcr.io/omarsalah26/rawi:latest`, `:X.Y.Z` | base: tiny-voca-ar, whisper-turbo, whisper-small |
| `ghcr.io/omarsalah26/rawi:cohere`, `:X.Y.Z-cohere` | base + `rawi[cohere]` with CPU-only PyTorch |

Both are built for `linux/amd64` and `linux/arm64` when a `v*` tag is pushed. To build the Cohere
variant yourself: `docker build -f docker/Dockerfile --target cohere -t rawi:cohere .`, and pass
`-e HF_TOKEN=hf_...` to `docker run`. Docker on macOS has no GPU access, so the Cohere image runs
on the CPU there; use the native install for MPS.

Useful settings (environment variables): `RAWI_KEEP_ALIVE` (default `5m`), `RAWI_API_KEY`
(require `Authorization: Bearer ...`), `RAWI_MAX_LOADED_MODELS`, `RAWI_MAX_UPLOAD_MB`,
`RAWI_LOG_LEVEL`.
