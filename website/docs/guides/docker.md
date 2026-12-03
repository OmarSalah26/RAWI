# Docker

The Rawi image runs `rawi serve` on port 11435 as a non-root user, with models stored in the
`/data` volume. Models are never baked into the image.

## Images

| Tag | Contents |
| --- | --- |
| `ghcr.io/omarsalah26/rawi:latest`, `:X.Y.Z` | Base: all TTS models and all Whisper models |
| `ghcr.io/omarsalah26/rawi:cohere`, `:X.Y.Z-cohere` | Base plus `rawi[cohere]` with CPU-only PyTorch |

Both are built for `linux/amd64` and `linux/arm64` when a release is tagged. Until the first
release is published, build the image yourself from a clone of the repository:

```bash
git clone https://github.com/OmarSalah26/RAWI.git && cd RAWI
docker build -f docker/Dockerfile -t rawi .                       # base
docker build -f docker/Dockerfile --target cohere -t rawi:cohere . # with Cohere STT
```

## Run

```bash
docker run -d --name rawi -p 11435:11435 -v rawi-data:/data rawi
docker exec rawi rawi pull tiny-voca-ar
docker exec rawi rawi pull whisper-turbo

curl http://localhost:11435/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model": "tiny-voca-ar", "input": "مرحبا بكم في راوي"}' -o hello.wav
```

The image's entry point is `rawi`, so any CLI command works:

```bash
docker run --rm -v rawi-data:/data rawi models available
docker run --rm -v rawi-data:/data rawi pull supertonic-3
docker exec rawi rawi ps
```

Pass settings with `-e`:

```bash
docker run -d --name rawi -p 11435:11435 -v rawi-data:/data \
  -e RAWI_KEEP_ALIVE=30m -e RAWI_API_KEY=change-me rawi
```

Inside the container, `RAWI_HOME=/data`, `RAWI_HOST=0.0.0.0` and `RAWI_PORT=11435` are already
set. The container has a health check on `/health`.

## Docker Compose

The repository ships `docker/docker-compose.yml` with a persistent volume and an optional
Open WebUI service:

```bash
docker compose -f docker/docker-compose.yml up -d
docker compose -f docker/docker-compose.yml exec rawi rawi pull tiny-voca-ar
docker compose -f docker/docker-compose.yml exec rawi rawi pull whisper-turbo

# Optional: Open WebUI on http://localhost:3000, already set up to use Rawi for voice
docker compose -f docker/docker-compose.yml --profile webui up -d
```

Compose reads `RAWI_KEEP_ALIVE`, `RAWI_API_KEY` and `HF_TOKEN` from your shell or a `.env` file
next to the compose file. See [Open WebUI](open-webui.md) for the voice setup.

## Cohere in Docker

```bash
docker run -d --name rawi -p 11435:11435 -v rawi-data:/data \
  -e HF_TOKEN=hf_... rawi:cohere
docker exec rawi rawi pull cohere-ar
```

Docker on macOS has no GPU access, so the Cohere image runs on the CPU there. For Apple GPU
(MPS) acceleration, use the [native install](../getting-started/installation.md).

There is no prebuilt image for `qwen3-asr` yet. Install the `qwen` extra natively, or build your
own image on top of the base one.

## Data and upgrades

- Models, settings (`/data/config.toml`) and the Hugging Face cache live in the `/data` volume, so
  they survive container upgrades.
- To upgrade: `docker pull` the new tag (or rebuild), then `docker rm -f rawi` and run it again
  with the same volume.
- To start fresh: `docker volume rm rawi-data`.
