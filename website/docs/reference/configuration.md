# Configuration

Rawi reads its settings from three places. Higher in this list wins:

1. Command-line options (`rawi serve --port 8080`).
2. Environment variables (`RAWI_PORT=8080`).
3. The config file `~/.rawi/config.toml` (or `$RAWI_HOME/config.toml`).
4. Built-in defaults.

## Settings

| Environment variable | `config.toml` key | Default | Description |
| --- | --- | --- | --- |
| `RAWI_HOME` | `home` | `~/.rawi` | Where models, settings and `models.local.yaml` live. Models go in `<home>/models/` |
| `RAWI_HOST` | `host` | `127.0.0.1` | Server bind address. `0.0.0.0` accepts connections from other machines |
| `RAWI_PORT` | `port` | `11435` | Server port (Ollama uses 11434) |
| `RAWI_DEVICE` | `device` | `auto` | `auto`, `cpu` or `mps`. Affects the PyTorch engines (Cohere, Qwen3); ONNX and Whisper engines use the CPU |
| `RAWI_KEEP_ALIVE` | `keep_alive` | `5m` | How long a model stays loaded after a request: `30s`, `10m`, `1h`, seconds, `0` (unload at once), `-1` (forever) |
| `RAWI_MAX_LOADED_MODELS` | `max_loaded_models` | `3` | Most models loaded at once; the least recently used idle model is unloaded first |
| `RAWI_NUM_PARALLEL` | `num_parallel` | `1` | Concurrent requests per loaded model |
| `RAWI_THREADS` | `threads` | `0` (auto) | CPU threads per engine |
| `RAWI_DEFAULT_TTS` | `default_tts` | `tiny-voca-ar` | Model used for `tts-1`, `tts-1-hd`, `gpt-4o-mini-tts` |
| `RAWI_DEFAULT_STT` | `default_stt` | `whisper-turbo` | Model used for `whisper-1`, `gpt-4o-transcribe`, `gpt-4o-mini-transcribe` |
| `RAWI_API_KEY` | `api_key` | unset | If set, requests need `Authorization: Bearer <key>` (except `/` and `/health`) |
| `RAWI_MAX_UPLOAD_MB` | `max_upload_mb` | `100` | Largest audio upload for transcription |
| `RAWI_LOG_LEVEL` | `log_level` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL` |
| `HF_TOKEN` | `hf_token` | unset | Hugging Face token, needed only to pull gated models (`cohere-ar`) |

`RAWI_HOME` decides where the config file is read from, so set it as an environment variable,
not in `config.toml`.

The client side of the CLI (`rawi run`, `rawi ps`) uses `RAWI_HOST`, `RAWI_PORT` and
`RAWI_API_KEY` to find a running server.

## Example `config.toml`

```toml
# ~/.rawi/config.toml
port = 11435
keep_alive = "30m"
max_loaded_models = 2
default_tts = "tiny-voca-ar-v2"
default_stt = "whisper-dialectal"
log_level = "INFO"
```

## Files under `RAWI_HOME`

```text
~/.rawi/
├── config.toml           # optional settings (this page)
├── models.local.yaml     # optional: your own model entries
└── models/
    ├── tiny-voca-ar/
    │   ├── rawi.json     # what was pulled: spec, resolved revision, size, date
    │   ├── onnx/…
    │   └── catt/…
    └── whisper-turbo/
        ├── rawi.json
        └── model.bin …
```

Deleting a folder under `models/` is the same as `rawi rm`. Copying `~/.rawi` to another
machine copies your models and settings.

## Common recipes

=== "Keep models loaded"

    ```bash
    RAWI_KEEP_ALIVE=-1 rawi serve
    ```

=== "Low memory"

    ```bash
    export RAWI_MAX_LOADED_MODELS=1 RAWI_KEEP_ALIVE=1m RAWI_DEFAULT_STT=whisper-small
    rawi serve
    ```

=== "Models on an external drive"

    ```bash
    export RAWI_HOME=/Volumes/Data/rawi
    rawi pull whisper-large-v3
    ```

=== "Shared on the LAN"

    ```bash
    export RAWI_API_KEY="$(openssl rand -hex 24)"
    rawi serve --host 0.0.0.0
    ```

=== "Dialect transcription by default"

    ```bash
    RAWI_DEFAULT_STT=whisper-dialectal rawi serve
    ```
