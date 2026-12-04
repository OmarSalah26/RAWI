# HTTP API reference

`rawi serve` listens on `http://127.0.0.1:11435` by default. It exposes:

- **OpenAI-compatible** routes under `/v1`.
- **Ollama-style** management routes under `/api`.
- `GET /health` and `GET /` for health checks.

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | [`/v1/audio/speech`](#text-to-speech) | Text to speech |
| `POST` | [`/v1/audio/transcriptions`](#speech-to-text) | Speech to text |
| `POST` | [`/v1/audio/translations`](#translations) | Not supported (501) |
| `GET` | [`/v1/models`](#list-models) | Downloaded models, OpenAI format |
| `POST` | [`/api/pull`](#pull-a-model) | Download a model (streams progress) |
| `GET` | [`/api/tags`](#downloaded-models) | Downloaded models, Ollama format |
| `POST` | [`/api/show`](#model-details) | A model's manifest and status |
| `DELETE` | [`/api/delete`](#delete-a-model) | Unload and delete a model |
| `GET` | [`/api/ps`](#loaded-models) | Models currently loaded |
| `GET` | [`/health`](#health) | Health and version |

FastAPI's interactive docs are also available at `/docs` (Swagger UI) and `/redoc` while the
server runs.

## Authentication

Off by default. If `RAWI_API_KEY` is set, every route except `/` and `/health` requires:

```http
Authorization: Bearer <RAWI_API_KEY>
```

A missing or wrong key returns `401` with code `invalid_api_key`.

## Errors

Errors use OpenAI's JSON shape. The message ends with a `Fix:` line naming the command or change
that solves it:

```json
{
  "error": {
    "message": "Model 'tiny-voca-ar' is not downloaded.\nFix: rawi pull tiny-voca-ar",
    "type": "invalid_request_error",
    "code": "model_not_pulled"
  }
}
```

All status codes and error codes are listed in the [errors reference](errors.md).

---

## Text to speech

```http
POST /v1/audio/speech
Content-Type: application/json
```

### Request body

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `model` | string | `tts-1` | A Rawi TTS model. `tts-1`, `tts-1-hd` and `gpt-4o-mini-tts` map to `RAWI_DEFAULT_TTS` |
| `input` | string | **required** | Text to speak, 1 to 20,000 characters |
| `voice` | string | model default | Voice id or name. Unknown names (e.g. `alloy`) use the default voice and add a warning |
| `response_format` | string | `wav` | `wav`, `flac`, `pcm`, `mp3`, `opus`, `aac` (the last three need ffmpeg) |
| `speed` | number | `1.0` | tiny-voca models 0.25 to 4.0; `supertonic-3`, F5 (SILMA, Habibi) and Kokoro (Nabra) models 0.5 to 2.0; Chatterbox and VoxCPM ignore it |
| `stream` | boolean | `false` | With `wav` or `pcm`, send audio sentence by sentence as it is generated |
| `keep_alive` | string or number | server default | How long to keep the model loaded: `"30s"`, `"10m"`, `"1h"`, seconds, `"0"`, `"-1"` |
| `pitch_shift` | number | `0.0` | Rawi extra: pitch shift in semitones (tiny-voca models) |
| `pitch_range` | number | `1.0` | Rawi extra: intonation multiplier (tiny-voca models) |

Unknown fields (such as OpenAI's `instructions`) are ignored.

### Response

The audio bytes, with `Content-Type` set to the format (`audio/wav`, `audio/flac`, `audio/mpeg`,
…). `pcm` is raw 16-bit little-endian mono at the model's sample rate (24,000 Hz for tiny-voca
models and most PyTorch models, 44,100 Hz for `supertonic-3`, 48,000 Hz for `voxcpm2`).

| Header | Description |
| --- | --- |
| `X-Rawi-Synthetic: true` | Always present: the audio is synthetic |
| `X-Rawi-Warnings` | Present when something was adjusted (voice fallback, skipped non-Arabic text). Percent-encoded UTF-8 |
| `X-Rawi-Processing-Ms` | Synthesis time in milliseconds (non-streaming responses) |

With `"stream": true`, the response uses chunked transfer encoding: a WAV header first (for
`wav`), then one chunk of PCM per sentence. Errors in the input are returned as JSON before
streaming starts.

### Examples

=== "curl"

    ```bash
    curl http://127.0.0.1:11435/v1/audio/speech \
      -H 'Content-Type: application/json' \
      -d '{
            "model": "tiny-voca-ar-v2",
            "input": "السلام عليكم. كيف حالك اليوم؟",
            "voice": "sf1",
            "response_format": "flac",
            "speed": 0.95
          }' \
      -o salam.flac
    ```

=== "Python"

    ```python
    from openai import OpenAI

    client = OpenAI(base_url="http://127.0.0.1:11435/v1", api_key="unused")
    client.audio.speech.create(
        model="tiny-voca-ar-v2",
        input="السلام عليكم. كيف حالك اليوم؟",
        voice="sf1",
        response_format="flac",
        speed=0.95,
    ).write_to_file("salam.flac")
    ```

=== "JavaScript"

    ```js
    const res = await fetch("http://127.0.0.1:11435/v1/audio/speech", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: "tiny-voca-ar", input: "السلام عليكم" }),
    });
    const wav = await res.arrayBuffer();
    ```

---

## Speech to text

```http
POST /v1/audio/transcriptions
Content-Type: multipart/form-data
```

### Form fields

| Field | Default | Description |
| --- | --- | --- |
| `file` | **required** | Audio file. WAV, FLAC, OGG natively; MP3, M4A, WebM and others with ffmpeg |
| `model` | `whisper-1` | A Rawi STT model. `whisper-1`, `gpt-4o-transcribe`, `gpt-4o-mini-transcribe` map to `RAWI_DEFAULT_STT` |
| `language` | `ar` | ISO 639-1 code, or `auto` to detect (Whisper and Qwen3) |
| `response_format` | `json` | `json`, `text` or `verbose_json` |
| `prompt` | | Context or spelling hints (Whisper models) |
| `temperature` | `0` | Sampling temperature (Whisper models) |
| `keep_alive` | server default | As for speech |

Uploads over `RAWI_MAX_UPLOAD_MB` (default 100 MB) are rejected with `413`.

### Response

=== "json"

    ```json
    {"text": "السلام عليكم. كيف حالك اليوم؟"}
    ```

=== "text"

    ```text
    السلام عليكم. كيف حالك اليوم؟
    ```

=== "verbose_json"

    ```json
    {
      "task": "transcribe",
      "language": "ar",
      "duration": 2.84,
      "text": "السلام عليكم. كيف حالك اليوم؟",
      "segments": [
        {"id": 0, "start": 0.0, "end": 1.2, "text": "السلام عليكم."},
        {"id": 1, "start": 1.3, "end": 2.84, "text": "كيف حالك اليوم؟"}
      ]
    }
    ```

    `segments` is present when the engine produces timestamps (Whisper models).

### Examples

=== "curl"

    ```bash
    curl http://127.0.0.1:11435/v1/audio/transcriptions \
      -F file=@salam.flac \
      -F model=whisper-turbo \
      -F language=ar \
      -F response_format=verbose_json
    ```

=== "Python"

    ```python
    with open("salam.flac", "rb") as f:
        result = client.audio.transcriptions.create(
            model="whisper-turbo", file=f, language="ar", response_format="verbose_json"
        )
    print(result.text)
    ```

---

## Translations

`POST /v1/audio/translations` returns `501` with code `not_implemented`. Rawi transcribes in the
spoken language and does not translate. Use `/v1/audio/transcriptions` instead.

## List models

```http
GET /v1/models
```

Downloaded models in OpenAI's list format, plus a `task` field:

```json
{
  "object": "list",
  "data": [
    {"id": "tiny-voca-ar", "object": "model", "created": 1764738764, "owned_by": "rawi", "task": "tts"},
    {"id": "whisper-turbo", "object": "model", "created": 1764738910, "owned_by": "rawi", "task": "stt"}
  ]
}
```

---

## Pull a model

```http
POST /api/pull
```

```json
{"name": "whisper-turbo", "stream": true}
```

`name` accepts `model:revision`. `model` is accepted as an alias of `name`. With `stream: true`
(the default) the response is NDJSON, one progress object per line:

```text
{"status": "pulling manifest", "name": "whisper-turbo"}
{"status": "pulling model.bin", "completed": 104857600, "total": 1617824864}
...
{"status": "success", "name": "whisper-turbo"}
```

A failure ends the stream with an error object (`{"error": {...}}`). With `stream: false`, the
request returns once, with `{"status": "success", "name": "..."}`.

```bash
curl -N http://127.0.0.1:11435/api/pull -d '{"name": "tiny-voca-ar"}'
```

## Downloaded models

```http
GET /api/tags
```

```json
{
  "models": [
    {
      "name": "tiny-voca-ar",
      "model": "tiny-voca-ar",
      "task": "tts",
      "size": 120586240,
      "digest": "a0123ed20dacf837d3fbfe686523bf563f4c5d84",
      "modified_at": "2026-12-03T05:12:44+00:00",
      "details": {"engine": "tiny_voca_onnx", "languages": ["ar"]}
    }
  ]
}
```

## Model details

```http
POST /api/show
```

```json
{"name": "cohere-ar"}
```

Returns `name`, the full manifest entry as `spec`, `pulled`, `revision` and `size` (when pulled),
and `loaded`.

## Delete a model

```http
DELETE /api/delete
```

```json
{"name": "whisper-small"}
```

Unloads the model if it is loaded, deletes its files, and returns `{"status": "success"}`.

## Loaded models

```http
GET /api/ps
```

```json
{
  "models": [
    {
      "name": "whisper-turbo",
      "task": "stt",
      "engine": "faster_whisper",
      "device": "cpu",
      "memory_mb": 1620,
      "loaded_at": "2026-12-03T06:05:01+00:00",
      "expires_at": "2026-12-03T06:10:40+00:00",
      "in_use": 0
    }
  ]
}
```

`expires_at` is `null` for models kept loaded with `keep_alive: "-1"`.

## Health

```http
GET /health      → {"status": "ok", "version": "0.0.1"}
GET /            → Rawi is running
```

Both are public even when an API key is set.
