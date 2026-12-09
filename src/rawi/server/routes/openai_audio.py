"""OpenAI-compatible audio endpoints."""

from __future__ import annotations

import base64
import json
import logging
import time
from collections.abc import AsyncIterator, Iterator
from typing import Annotated, Any
from urllib.parse import quote

import anyio
from fastapi import APIRouter, Depends, File, Form, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
from starlette.concurrency import iterate_in_threadpool

from rawi.audio.io import CONTENT_TYPES, FORMATS, decode, encode, to_pcm16, wav_header
from rawi.engines.base import SpeechResult, STTEngine, TTSEngine
from rawi.errors import InvalidInputError, RawiError
from rawi.registry.manifest import ModelSpec
from rawi.server.schemas import SpeechRequest
from rawi.server.state import AppState, get_state

log = logging.getLogger("rawi.server.speech")

router = APIRouter(prefix="/v1")

TTS_ALIASES = {"tts-1", "tts-1-hd", "gpt-4o-mini-tts"}
STT_ALIASES = {"whisper-1", "gpt-4o-transcribe", "gpt-4o-mini-transcribe"}
TRANSCRIPT_FORMATS = ("json", "text", "verbose_json")
# Formats whose pieces can be sent back to back: raw PCM16 (after one WAV header for wav),
# and MP3 / AAC (ADTS) frames, which decoders read as one stream when concatenated.
STREAMABLE = ("wav", "pcm", "mp3", "aac")


def _resolve(state: AppState, model: str, task: str) -> ModelSpec:
    aliases = TTS_ALIASES if task == "tts" else STT_ALIASES
    default = state.settings.default_tts if task == "tts" else state.settings.default_stt
    spec = state.manager.resolve(default if model in aliases or not model else model)
    if spec.task != task:
        other = "/v1/audio/speech" if spec.task == "tts" else "/v1/audio/transcriptions"
        raise InvalidInputError(
            f"'{spec.name}' is a {spec.task.upper()} model and cannot be used here.",
            fix=f"Use it with {other}, or pick a {task.upper()} model (GET /v1/models)",
        )
    return spec


def _speech_headers(warnings: list[str], extra: dict[str, str] | None = None) -> dict[str, str]:
    headers = {"X-Rawi-Synthetic": "true"}
    if warnings:
        # Header values must be latin-1: percent-encode Arabic text.
        headers["X-Rawi-Warnings"] = quote("; ".join(warnings)[:1000], safe=" :;,'()")
    headers.update(extra or {})
    return headers


@router.post("/audio/speech")
async def speech(body: SpeechRequest, state: Annotated[AppState, Depends(get_state)]) -> Response:
    fmt = body.response_format.lower()
    if fmt not in FORMATS:
        raise InvalidInputError(
            f"Unsupported response_format '{fmt}'. Supported: {', '.join(FORMATS)}.",
            fix="Use response_format=wav",
        )
    spec = _resolve(state, body.model, "tts")
    opts: dict[str, Any] = {"pitch_shift": body.pitch_shift, "pitch_range": body.pitch_range}

    sse = body.stream_format == "sse"
    if body.stream or sse:
        if fmt not in STREAMABLE:
            raise InvalidInputError(
                f"response_format '{fmt}' cannot be streamed. "
                f"Streaming supports: {', '.join(STREAMABLE)}.",
                fix='Use "response_format": "pcm" (or wav, mp3, aac), or drop "stream"',
            )
        return await _stream_speech(state, spec, body, fmt, opts, sse)

    started = time.perf_counter()
    async with state.manager.use(spec.name, body.keep_alive) as engine:
        assert isinstance(engine, TTSEngine)
        result: SpeechResult = await anyio.to_thread.run_sync(
            lambda: engine.synthesize(body.input, voice=body.voice, speed=body.speed, **opts)
        )
    data = await anyio.to_thread.run_sync(encode, result.audio, result.sample_rate, fmt)
    return Response(
        data,
        media_type=CONTENT_TYPES[fmt],
        headers=_speech_headers(
            result.warnings,
            {"X-Rawi-Processing-Ms": str(int((time.perf_counter() - started) * 1000))},
        ),
    )


async def _stream_speech(
    state: AppState,
    spec: ModelSpec,
    body: SpeechRequest,
    fmt: str,
    opts: dict[str, Any],
    sse: bool,
) -> Response:
    """Send audio piece by piece (sentence, or clause of a long sentence) as it is generated.

    ``sse=False``: chunked transfer of raw audio bytes (a WAV header first for wav).
    ``sse=True``: OpenAI's server-sent events, ``speech.audio.delta`` with base64 audio, then
    ``speech.audio.done``. Errors before the first piece get a normal JSON error response.
    """
    ctx = state.manager.use(spec.name, body.keep_alive)
    engine = await ctx.__aenter__()
    assert isinstance(engine, TTSEngine)
    sample_rate = getattr(engine, "sample_rate", spec.sample_rate or 24000)
    chunks: Iterator[SpeechResult] = engine.synthesize_stream(
        body.input, voice=body.voice, speed=body.speed, **opts
    )

    def piece_bytes(result: SpeechResult | None, first: bool) -> bytes:
        data = b""
        if first and fmt == "wav":
            data = wav_header(result.sample_rate if result else sample_rate)
        if result is None or not result.audio.size:
            return data
        if fmt in ("wav", "pcm"):
            return data + to_pcm16(result.audio)
        return data + encode(result.audio, result.sample_rate, fmt)

    started = time.perf_counter()
    try:  # surface input errors (e.g. no Arabic text, no ffmpeg) before the 200 status is sent
        first = await anyio.to_thread.run_sync(next, chunks, None)
        first_bytes = await anyio.to_thread.run_sync(piece_bytes, first, True)
    except BaseException:
        await ctx.__aexit__(None, None, None)
        raise
    first_ms = int((time.perf_counter() - started) * 1000)

    async def pieces() -> AsyncIterator[bytes]:
        yield first_bytes
        async for chunk in iterate_in_threadpool(chunks):
            yield await anyio.to_thread.run_sync(piece_bytes, chunk, False)

    async def audio_stream() -> AsyncIterator[bytes]:
        try:
            async for data in pieces():
                if data:
                    yield data
        except Exception:
            # Headers are already sent: all we can do is end the stream early.
            log.exception("speech stream failed after the first chunk")
        finally:
            await ctx.__aexit__(None, None, None)

    def event(payload: dict[str, Any]) -> bytes:
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()

    async def sse_stream() -> AsyncIterator[bytes]:
        try:
            async for data in pieces():
                if data:
                    audio = base64.b64encode(data).decode()
                    yield event({"type": "speech.audio.delta", "audio": audio})
            # Local models have no token billing; the counts are zero for OpenAI clients.
            usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
            yield event({"type": "speech.audio.done", "usage": usage})
        except RawiError as exc:
            yield event({"type": "error", **exc.to_openai()})
        except Exception as exc:
            log.exception("speech stream failed after the first chunk")
            err = {"message": f"Internal error: {exc}", "type": "server_error"}
            yield event({"type": "error", "error": {**err, "code": "internal_error"}})
        finally:
            await ctx.__aexit__(None, None, None)

    warnings = first.warnings if first is not None else []
    headers = _speech_headers(warnings, {"X-Rawi-First-Chunk-Ms": str(first_ms)})
    if sse:
        headers["Cache-Control"] = "no-cache"
        return StreamingResponse(sse_stream(), media_type="text/event-stream", headers=headers)
    return StreamingResponse(audio_stream(), media_type=CONTENT_TYPES[fmt], headers=headers)


@router.post("/audio/transcriptions")
async def transcriptions(
    state: Annotated[AppState, Depends(get_state)],
    file: Annotated[UploadFile, File()],
    model: Annotated[str, Form()] = "whisper-1",
    language: Annotated[str | None, Form()] = None,
    prompt: Annotated[str | None, Form()] = None,
    response_format: Annotated[str, Form()] = "json",
    temperature: Annotated[float | None, Form()] = None,
    keep_alive: Annotated[str | None, Form()] = None,
) -> Response:
    if response_format not in TRANSCRIPT_FORMATS:
        raise InvalidInputError(
            f"Unsupported response_format '{response_format}'. "
            f"Supported: {', '.join(TRANSCRIPT_FORMATS)}.",
            fix="Use response_format=json",
        )
    spec = _resolve(state, model, "stt")
    limit = state.settings.max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise UploadTooLargeError(state.settings.max_upload_mb)
    audio, sr = await anyio.to_thread.run_sync(decode, data, 16000)
    lang = None if language == "auto" else (language or "ar")
    async with state.manager.use(spec.name, keep_alive) as engine:
        assert isinstance(engine, STTEngine)
        result = await anyio.to_thread.run_sync(
            lambda: engine.transcribe(
                audio, sr, language=lang, prompt=prompt, temperature=temperature
            )
        )
    if response_format == "text":
        return PlainTextResponse(result.text)
    if response_format == "json":
        return JSONResponse({"text": result.text})
    verbose: dict[str, Any] = {
        "task": "transcribe",
        "language": result.language,
        "duration": round(result.duration_s, 3),
        "text": result.text,
    }
    if result.segments is not None:
        verbose["segments"] = [
            {"id": i, "start": s.start, "end": s.end, "text": s.text}
            for i, s in enumerate(result.segments)
        ]
    if result.analysis is not None:  # Rawi extension (EgyTalk-AURA); OpenAI clients ignore it
        verbose["analysis"] = result.analysis
    return JSONResponse(verbose)


@router.post("/audio/translations")
async def translations() -> Response:
    raise TranslationNotSupportedError()


@router.get("/models")
async def models(state: Annotated[AppState, Depends(get_state)]) -> dict[str, Any]:
    data = []
    for m in state.store.list():
        created = 0
        try:
            from datetime import datetime

            created = int(datetime.fromisoformat(m.pulled_at).timestamp())
        except ValueError:
            pass
        data.append(
            {
                "id": m.name,
                "object": "model",
                "created": created,
                "owned_by": "rawi",
                "task": m.spec.task,
            }
        )
    return {"object": "list", "data": data}


class UploadTooLargeError(RawiError):
    http_status = 413
    error_type = "invalid_request_error"
    code = "file_too_large"

    def __init__(self, limit_mb: int) -> None:
        super().__init__(
            f"The uploaded file is larger than {limit_mb} MB.",
            fix="Send a shorter file, or raise the limit with RAWI_MAX_UPLOAD_MB",
        )


class TranslationNotSupportedError(RawiError):
    http_status = 501
    error_type = "invalid_request_error"
    code = "not_implemented"

    def __init__(self) -> None:
        super().__init__(
            "Translation is not supported in Rawi v1.",
            fix="Use /v1/audio/transcriptions (language=ar) instead",
        )
