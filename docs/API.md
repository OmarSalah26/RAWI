# Rawi HTTP API

`rawi serve` listens on `http://127.0.0.1:11435` (`RAWI_HOST`, `RAWI_PORT`). It speaks two
dialects:

- **OpenAI-compatible** under `/v1`: point any OpenAI SDK or app at
  `http://127.0.0.1:11435/v1` and it works unchanged.
- **Ollama-style management** under `/api`: pull, list, inspect, delete and see loaded models.

Models load on first use and stay loaded for `keep_alive` (default `5m`, `RAWI_KEEP_ALIVE`).

## Authentication

Off by default (the server binds to localhost). Set `RAWI_API_KEY` to require
`Authorization: Bearer <key>` on every route except `/` and `/health`. OpenAI SDKs send the key you
pass as `api_key`; with auth off, any value works.

## Errors

Every error uses OpenAI's shape, with a message that says how to fix it:

```json
{"error": {"message": "Model 'tiny-voca-ar' is not downloaded.\nFix: rawi pull tiny-voca-ar",
           "type": "invalid_request_error", "code": "model_not_pulled"}}
```

| Status | `code` | When |
| --- | --- | --- |
| 400 | `invalid_input` | bad field, wrong task for the model, no Arabic text, unsupported format, mp3/opus/aac output without ffmpeg |
| 400 | `missing_extra` | model needs an optional extra, e.g. `rawi[cohere]` |
| 401 | `invalid_api_key` / `gated_model` | missing or wrong `RAWI_API_KEY`; gated model without access |
| 404 | `model_not_found` / `model_not_pulled` | unknown name (with suggestions); not downloaded yet |
| 413 | `file_too_large` | upload over `RAWI_MAX_UPLOAD_MB` (default 100) |
| 415 | `ffmpeg_required` | the upload's format needs ffmpeg to decode, which is not installed |
| 422 | `bad_audio` | the upload could not be decoded |
| 501 | `not_implemented` | `/v1/audio/translations` |

## Text to speech: `POST /v1/audio/speech`

JSON body:

| Field | Default | Notes |
| --- | --- | --- |
| `model` | `tts-1` | a Rawi TTS model (`tiny-voca-ar`); `tts-1`, `tts-1-hd`, `gpt-4o-mini-tts` map to `RAWI_DEFAULT_TTS` |
| `input` | required | Arabic text, up to 20,000 characters; long text is split into sentences |
| `voice` | model default | OpenAI voice names (`alloy`, …) fall back to the default voice with a warning |
| `response_format` | `wav` | `wav`, `flac`, `pcm` (16-bit mono), `mp3`, `opus`, `aac` (the last three need ffmpeg). OpenAI's default is mp3; Rawi's is wav. |
| `speed` | `1.0` | 0.25 to 4.0 |
| `stream` | `false` | `true` with `wav` or `pcm` sends one chunk per sentence as it is synthesized |
| `keep_alive` | server default | e.g. `"30s"`, `"10m"`, `"0"` (unload after this request), `"-1"` (keep loaded) |
| `pitch_shift` | `0.0` | Rawi extra: semitones |
| `pitch_range` | `1.0` | Rawi extra: pitch variation (intonation) multiplier |

Response headers: `X-Rawi-Synthetic: true` (always), `X-Rawi-Warnings` (percent-encoded, e.g. a
voice fallback or a skipped span), `X-Rawi-Processing-Ms`.

```bash
curl http://127.0.0.1:11435/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model": "tiny-voca-ar", "input": "السلام عليكم. كيف حالك اليوم؟"}' \
  -o salam.wav
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:11435/v1", api_key="unused")
client.audio.speech.create(
    model="tiny-voca-ar", voice="alloy", input="مرحبًا بكم في راوي"
).write_to_file("hello.wav")

# Stream raw PCM (24 kHz, 16-bit, mono) sentence by sentence:
with client.audio.speech.with_streaming_response.create(
    model="tiny-voca-ar", voice="alloy", response_format="pcm",
    input="الجملة الأولى. الجملة الثانية.",
) as resp:
    for chunk in resp.iter_bytes():
        ...  # feed an audio device
```

## Speech to text: `POST /v1/audio/transcriptions`

Multipart form:

| Field | Default | Notes |
| --- | --- | --- |
| `file` | required | wav, flac, ogg directly; mp3, m4a, webm and others through ffmpeg |
| `model` | `whisper-1` | a Rawi STT model (`whisper-turbo`, `whisper-small`, `cohere-ar`); `whisper-1`, `gpt-4o-transcribe`, `gpt-4o-mini-transcribe` map to `RAWI_DEFAULT_STT` |
| `language` | `ar` | ISO code, or `auto` to detect (Whisper only) |
| `response_format` | `json` | `json` (`{"text": …}`), `text`, `verbose_json` (language, duration, segments; plus `analysis` from `egytalk-aura`: speakers, emotion, noise per 30 s piece) |
| `prompt`, `temperature` | | passed to the engine where supported |
| `keep_alive` | server default | as above |

```bash
curl http://127.0.0.1:11435/v1/audio/transcriptions \
  -F file=@salam.wav -F model=whisper-turbo -F response_format=verbose_json
```

```python
with open("salam.wav", "rb") as f:
    print(client.audio.transcriptions.create(model="whisper-1", file=f).text)
```

`POST /v1/audio/translations` returns 501: Rawi transcribes in the spoken language and does not
translate.

## Models: `GET /v1/models`

Lists downloaded models in OpenAI's format, plus a `task` field (`tts` or `stt`).

## Management (`/api`)

| Route | Body | Returns |
| --- | --- | --- |
| `POST /api/pull` | `{"name": "tiny-voca-ar", "stream": true}` | NDJSON progress lines, ending with `{"status": "success"}` (or an error object); `stream: false` returns one JSON object |
| `GET /api/tags` | | downloaded models with size, revision, engine, languages |
| `POST /api/show` | `{"name": "cohere-ar"}` | the manifest entry, whether it is pulled and loaded |
| `DELETE /api/delete` | `{"name": "whisper-small"}` | unloads and deletes the model files |
| `GET /api/ps` | | loaded models: device, memory estimate, expiry, requests in flight |

```bash
curl -N http://127.0.0.1:11435/api/pull -d '{"name": "whisper-turbo"}'
curl http://127.0.0.1:11435/api/ps
```

`GET /health` returns `{"status": "ok", "version": …}`; `GET /` returns `Rawi is running`.

## Using Rawi from apps

**Open WebUI** (Admin Settings > Audio):

- Speech-to-Text engine: *OpenAI*, API base URL `http://<rawi-host>:11435/v1`, any API key
  (or your `RAWI_API_KEY`), model `whisper-turbo`.
- Text-to-Speech engine: *OpenAI*, same base URL and key, model `tiny-voca-ar`, voice `default`.

From Docker, use `http://host.docker.internal:11435/v1`, or run both with
`docker/docker-compose.yml --profile webui`, which configures this for you.

Any other OpenAI-compatible client works the same way: set the base URL and pick a Rawi model name
(or keep `tts-1` / `whisper-1` and let the server map them to the defaults).
