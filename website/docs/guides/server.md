# Running the server

`rawi serve` starts an HTTP server with two APIs:

- **OpenAI-compatible** endpoints under `/v1` (`/v1/audio/speech`, `/v1/audio/transcriptions`,
  `/v1/models`).
- **Ollama-style** management endpoints under `/api` (`pull`, `tags`, `show`, `delete`, `ps`).

```bash
rawi serve
# Rawi 0.0.1 listening on http://127.0.0.1:11435 (OpenAI base URL: http://127.0.0.1:11435/v1)
```

The default port is **11435**, one above Ollama's 11434, so both can run side by side.

## Options

```bash
rawi serve --host 0.0.0.0 --port 8080 --keep-alive 30m --device cpu
```

| Option | Environment variable | Default |
| --- | --- | --- |
| `--host` | `RAWI_HOST` | `127.0.0.1` |
| `--port` | `RAWI_PORT` | `11435` |
| `--keep-alive` | `RAWI_KEEP_ALIVE` | `5m` |
| `--device` | `RAWI_DEVICE` | `auto` (`cpu` or `mps` to force) |

Everything else (API key, upload limit, number of loaded models, threads) is set with
[environment variables or `~/.rawi/config.toml`](../reference/configuration.md).

## How models are loaded

Rawi manages memory the way Ollama does:

1. A model **loads on its first request**. Concurrent first requests share one load.
2. After each request, the model stays loaded for `keep_alive` (default 5 minutes).
3. An expired model is unloaded within about 15 seconds.
4. At most `RAWI_MAX_LOADED_MODELS` (default 3) are loaded at once. When a new one is needed, the
   least recently used idle model is unloaded. A model that is handling a request is never
   unloaded.

`keep_alive` values: a duration (`"30s"`, `"10m"`, `"1h"`, or a number of seconds), `"0"` to
unload right after the request, or `"-1"` to keep the model loaded until the server stops. Set it
for the whole server with `--keep-alive`, or per request with the `keep_alive` field.

```bash
rawi ps
```

```text
NAME           TASK  DEVICE  MEMORY   EXPIRES                    IN USE
tiny-voca-ar   tts   cpu     115 MB   2026-12-03T06:15:02+00:00  0
whisper-turbo  stt   cpu     1.6 GB   2026-12-03T06:14:40+00:00  0
```

`MEMORY` is an estimate based on the model's download size.

## Requests in parallel

Each loaded model handles `RAWI_NUM_PARALLEL` requests at a time (default 1); others wait their
turn. Different models run in parallel. Raise it if you have spare CPU cores, and use
`RAWI_THREADS` to cap the threads each engine uses.

## Security

By default the server listens only on `127.0.0.1`, so only your own computer can reach it, and
no API key is needed.

To expose it on your network:

```bash
export RAWI_API_KEY="$(openssl rand -hex 24)"
rawi serve --host 0.0.0.0
```

With `RAWI_API_KEY` set, every request except `GET /` and `GET /health` must send
`Authorization: Bearer <key>`. OpenAI SDKs send it when you pass `api_key=...`. Rawi has no TLS;
put a reverse proxy (Caddy, nginx) in front of it for HTTPS.

## Health checks

```bash
curl http://127.0.0.1:11435/health      # {"status": "ok", "version": "0.0.1"}
curl http://127.0.0.1:11435/            # Rawi is running
```

Both are public even when an API key is set, and are logged at DEBUG level so probes don't flood
the log.

## Running in the background

=== "macOS (launchd)"

    Save as `~/Library/LaunchAgents/dev.rawi.serve.plist` (adjust the path to `rawi`, see
    `which rawi`):

    ```xml
    <?xml version="1.0" encoding="UTF-8"?>
    <!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
    <plist version="1.0">
    <dict>
      <key>Label</key><string>dev.rawi.serve</string>
      <key>ProgramArguments</key>
      <array><string>/Users/YOU/.local/bin/rawi</string><string>serve</string></array>
      <key>RunAtLoad</key><true/>
      <key>KeepAlive</key><true/>
      <key>StandardErrorPath</key><string>/tmp/rawi.log</string>
    </dict>
    </plist>
    ```

    ```bash
    launchctl load ~/Library/LaunchAgents/dev.rawi.serve.plist
    ```

=== "Linux (systemd user service)"

    Save as `~/.config/systemd/user/rawi.service`:

    ```ini
    [Unit]
    Description=Rawi speech server

    [Service]
    ExecStart=%h/.local/bin/rawi serve
    Restart=on-failure

    [Install]
    WantedBy=default.target
    ```

    ```bash
    systemctl --user enable --now rawi
    ```

=== "Docker"

    See the [Docker guide](docker.md): the container runs `rawi serve` and restarts with Docker.
