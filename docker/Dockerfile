# syntax=docker/dockerfile:1.7
#
# Rawi container images.
#
#   docker build -f docker/Dockerfile -t rawi .                   # base: tiny-voca-ar, whisper-*
#   docker build -f docker/Dockerfile --target cohere -t rawi:cohere .   # + Cohere STT (CPU torch)
#
# Models live in the /data volume (RAWI_HOME), never in the image.

ARG PYTHON_VERSION=3.11

# ---- build: resolve the locked environment into /app/.venv ------------------------------------
FROM python:${PYTHON_VERSION}-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /src
# Dependencies first (cached unless the lock changes), then the project itself.
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project
COPY src ./src
COPY LICENSE NOTICE ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable

# ---- build-cohere: add rawi[cohere] with CPU-only torch -----------------------------------------
FROM build AS build-cohere
# CPU wheels keep the image a few GB smaller than the default CUDA build. The torch pin is taken
# from the cohere export of uv.lock (the lock holds several torch versions because some extras
# conflict), so the rest of the locked set stays consistent; torch's CUDA-only dependencies
# (nvidia-*, cuda-*, triton) are dropped from the export, and --no-deps keeps them from coming
# back. uv evaluates the export's environment markers, so only the line for this Python applies.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv export --frozen --no-dev --extra cohere --no-hashes --no-emit-project > /tmp/cohere-all.txt && \
    grep -E '^torch==' /tmp/cohere-all.txt > /tmp/torch.txt && \
    test -s /tmp/torch.txt && \
    uv pip install --python /app/.venv/bin/python \
        --index-url https://download.pytorch.org/whl/cpu -r /tmp/torch.txt && \
    grep -vE '^(torch==|nvidia-|cuda-|triton==)' /tmp/cohere-all.txt > /tmp/cohere.txt && \
    uv pip install --python /app/.venv/bin/python --no-deps -r /tmp/cohere.txt && \
    uv pip check --python /app/.venv/bin/python

# ---- runtime ------------------------------------------------------------------------------------
# The venv is copied in last, by `base` and `cohere` below. Each stage copies its own venv onto
# this one: copying the cohere venv over the base one would leave the base packages' metadata
# behind (COPY merges folders), so Python could see two versions of a package.
FROM python:${PYTHON_VERSION}-slim AS runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 --shell /usr/sbin/nologin rawi \
    && mkdir -p /data \
    && chown rawi:rawi /data
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    RAWI_HOME=/data \
    RAWI_HOST=0.0.0.0 \
    RAWI_PORT=11435 \
    HF_HOME=/data/.hf-cache
USER rawi
WORKDIR /data
VOLUME ["/data"]
EXPOSE 11435
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import os,urllib.request; urllib.request.urlopen(f\"http://127.0.0.1:{os.environ.get('RAWI_PORT','11435')}/health\", timeout=4)"]
LABEL org.opencontainers.image.title="rawi" \
      org.opencontainers.image.description="Local Arabic TTS/STT runtime with an OpenAI-compatible API" \
      org.opencontainers.image.source="https://github.com/OmarSalah26/RAWI" \
      org.opencontainers.image.licenses="Apache-2.0"
ENTRYPOINT ["rawi"]
CMD ["serve"]

FROM runtime AS base
COPY --from=build --chown=rawi:rawi /app/.venv /app/.venv

FROM runtime AS cohere
COPY --from=build-cohere --chown=rawi:rawi /app/.venv /app/.venv

# Default target when no --target is given.
FROM base
