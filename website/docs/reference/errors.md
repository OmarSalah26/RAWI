# Errors

Rawi's errors always say what went wrong and how to fix it. In the terminal you see:

```text
Error: Model 'whisper-turbo' is not downloaded.
Fix: rawi pull whisper-turbo
```

Through the API, the same error uses OpenAI's JSON shape, so OpenAI SDKs raise their usual
exceptions:

```json
{
  "error": {
    "message": "Model 'whisper-turbo' is not downloaded.\nFix: rawi pull whisper-turbo",
    "type": "invalid_request_error",
    "code": "model_not_pulled"
  }
}
```

## Error codes

| HTTP | `code` | `type` | When | Fix |
| --- | --- | --- | --- | --- |
| 400 | `invalid_input` | `invalid_request_error` | Bad value (speed out of range, unknown format), wrong task for the model, no Arabic text, empty text | Follow the `Fix:` line |
| 400 | `invalid_request` | `invalid_request_error` | The request body failed validation (missing `input`, wrong type) | Check the field named in the message |
| 400 | `missing_extra` | `invalid_request_error` | The model needs an optional extra (`cohere`, `qwen`) | Install `rawi[<extra>]` |
| 401 | `invalid_api_key` | `authentication_error` | `RAWI_API_KEY` is set and the request has no or a wrong key | Send `Authorization: Bearer <key>` |
| 401 | `gated_model` | `authentication_error` | Hugging Face refused a gated download | Accept the terms on the model page, set `HF_TOKEN` |
| 404 | `model_not_found` | `invalid_request_error` | Unknown model name (the message suggests close names) | `rawi models available` |
| 404 | `model_not_pulled` | `invalid_request_error` | Known model, not downloaded | `rawi pull <model>` |
| 404 | `not_found` | `invalid_request_error` | Unknown URL | Check the path |
| 413 | `file_too_large` | `invalid_request_error` | Upload over `RAWI_MAX_UPLOAD_MB` | Send a shorter file or raise the limit |
| 415 | `ffmpeg_required` | `invalid_request_error` | The audio format needs ffmpeg, which is not installed | `brew install ffmpeg` / `apt-get install ffmpeg` |
| 422 | `bad_audio` | `invalid_request_error` | The upload could not be decoded | Check the file plays; convert to WAV |
| 500 | `invalid_manifest` | `server_error` | `models.local.yaml` is not valid | Fix or remove the file |
| 500 | `internal_error` | `server_error` | Unexpected failure | Check the server log, [open an issue](https://github.com/OmarSalah26/RAWI/issues) |
| 501 | `not_implemented` | `invalid_request_error` | `/v1/audio/translations` | Use `/v1/audio/transcriptions` |
| 501 | `engine_unavailable` | `invalid_request_error` | The manifest names an engine this version can't run | Upgrade Rawi or pick another model |
| 502 | `download_failed` | `server_error` | Network error or checksum mismatch while pulling | Retry; check your connection |

## Warnings

Some problems don't stop the request. Rawi does its best and tells you:

- An unknown voice name: the default voice is used.
- Non-Arabic text in a tiny-voca request: it is skipped.
- A single word too long to pronounce: it is skipped.

The CLI prints these as `Warning:` lines. The API returns them in the `X-Rawi-Warnings` response
header, percent-encoded. Decode in Python with `urllib.parse.unquote(resp.headers["X-Rawi-Warnings"])`.
