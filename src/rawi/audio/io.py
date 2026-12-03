"""Audio decoding and encoding.

Decode: soundfile (wav/flac/ogg) → ffmpeg on PATH (mp3/m4a/webm/…) → 415 error with a fix.
Encode: wav (PCM16), flac, pcm (raw s16le) natively; mp3/opus/aac through ffmpeg.
numpy, soundfile and soxr are imported lazily.
"""

from __future__ import annotations

import io
import shutil
import subprocess
import wave
from typing import TYPE_CHECKING

from rawi.errors import BadAudioError, FfmpegRequiredError, InvalidInputError

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

    FloatArray = npt.NDArray[np.float32]

NATIVE_FORMATS = ("wav", "flac", "pcm")
FFMPEG_FORMATS = ("mp3", "opus", "aac")
FORMATS = NATIVE_FORMATS + FFMPEG_FORMATS
_PREFER_FFMPEG = {"MP3"}

CONTENT_TYPES = {
    "wav": "audio/wav",
    "flac": "audio/flac",
    "pcm": "audio/pcm",
    "mp3": "audio/mpeg",
    "opus": "audio/ogg",
    "aac": "audio/aac",
}

_FFMPEG_ENCODE_ARGS = {
    "mp3": ["-f", "mp3", "-codec:a", "libmp3lame", "-q:a", "4"],
    "opus": ["-f", "ogg", "-codec:a", "libopus", "-b:a", "48k"],
    "aac": ["-f", "adts", "-codec:a", "aac", "-b:a", "96k"],
}


def ffmpeg_path() -> str | None:
    return shutil.which("ffmpeg")


# ---- decoding --------------------------------------------------------------------------------


def to_mono(audio: npt.NDArray[np.floating]) -> FloatArray:
    import numpy as np

    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1, dtype=np.float32)
    return arr.reshape(-1)


def resample(audio: FloatArray, sr_in: int, sr_out: int) -> FloatArray:
    if sr_in == sr_out:
        return audio
    import numpy as np
    import soxr

    out: FloatArray = soxr.resample(audio, sr_in, sr_out).astype(np.float32, copy=False)
    return out


def _decode_ffmpeg(data: bytes, target_sr: int) -> FloatArray:
    import numpy as np

    exe = ffmpeg_path()
    if exe is None:
        raise FfmpegRequiredError("this")
    proc = subprocess.run(
        [
            exe,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-f",
            "f32le",
            "-ac",
            "1",
            "-ar",
            str(target_sr),
            "pipe:1",
        ],
        input=data,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        msg = proc.stderr.decode(errors="replace").strip().splitlines()[-1:] or ["no audio"]
        raise BadAudioError(
            f"Could not decode the audio: {msg[0]}",
            fix="Send WAV, FLAC, OGG, MP3, M4A or WebM audio",
        )
    return np.frombuffer(proc.stdout, dtype="<f4").astype(np.float32)


def decode(data: bytes, target_sr: int | None = 16000) -> tuple[FloatArray, int]:
    """Bytes of any supported file → (mono float32, sample rate). Resamples if ``target_sr``."""
    if not data:
        raise BadAudioError("The audio file is empty.", fix="Send a non-empty audio file")
    import soundfile as sf

    try:
        info = sf.info(io.BytesIO(data))
        # libsndfile misreports the length of VBR MP3 read from memory: prefer ffmpeg there.
        if info.format in _PREFER_FFMPEG and ffmpeg_path() is not None:
            raise RuntimeError("prefer ffmpeg")
        raw, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
    except (sf.LibsndfileError, RuntimeError, TypeError):
        sr = target_sr or 16000
        audio = _decode_ffmpeg(data, sr)
    else:
        audio = to_mono(raw)
    if audio.size == 0:
        raise BadAudioError("The audio file has no samples.", fix="Send a non-empty audio file")
    if target_sr and sr != target_sr:
        audio, sr = resample(audio, sr, target_sr), target_sr
    return audio, int(sr)


# ---- encoding --------------------------------------------------------------------------------


def to_pcm16(audio: npt.NDArray[np.floating]) -> bytes:
    import numpy as np

    clipped = np.clip(np.nan_to_num(audio, nan=0.0), -1.0, 1.0)
    pcm: bytes = (clipped * 32767.0).astype("<i2").tobytes()
    return pcm


def encode_wav(audio: npt.NDArray[np.floating], sample_rate: int) -> bytes:
    """Mono float audio in [-1, 1] → 16-bit PCM WAV bytes."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(to_pcm16(audio))
    return buf.getvalue()


def wav_header(sample_rate: int, data_len: int = 0xFFFFFFFF - 36) -> bytes:
    """A WAV header for streaming when the final length is unknown (max size placeholder)."""
    import struct

    return (
        b"RIFF"
        + struct.pack("<I", min(data_len + 36, 0xFFFFFFFF))
        + b"WAVE"
        + b"fmt "
        + struct.pack("<IHHIIHH", 16, 1, 1, sample_rate, sample_rate * 2, 2, 16)
        + b"data"
        + struct.pack("<I", data_len)
    )


def encode(audio: npt.NDArray[np.floating], sample_rate: int, fmt: str = "wav") -> bytes:
    """Encode mono float audio. Raises a clear error for unknown formats or missing ffmpeg."""
    fmt = fmt.lower()
    if fmt == "wav":
        return encode_wav(audio, sample_rate)
    if fmt == "pcm":
        return to_pcm16(audio)
    if fmt == "flac":
        import soundfile as sf

        buf = io.BytesIO()
        sf.write(buf, to_mono(audio), sample_rate, format="FLAC", subtype="PCM_16")
        return buf.getvalue()
    if fmt in FFMPEG_FORMATS:
        exe = ffmpeg_path()
        if exe is None:
            err = FfmpegRequiredError(fmt)
            raise InvalidInputError(err.message, fix=err.fix)
        proc = subprocess.run(
            [
                exe,
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "s16le",
                "-ac",
                "1",
                "-ar",
                str(sample_rate),
                "-i",
                "pipe:0",
                *_FFMPEG_ENCODE_ARGS[fmt],
                "pipe:1",
            ],
            input=to_pcm16(audio),
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            raise InvalidInputError(
                f"ffmpeg could not encode {fmt}: {proc.stderr.decode(errors='replace')[-200:]}",
                fix="Use response_format=wav",
            )
        return proc.stdout
    raise InvalidInputError(
        f"Unsupported audio format '{fmt}'. Supported: {', '.join(FORMATS)}.",
        fix="Use response_format=wav",
    )
