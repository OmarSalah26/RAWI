from __future__ import annotations

import io

import numpy as np
import pytest
import soundfile as sf

from rawi.audio import io as aio
from rawi.audio.vad import is_silent, trim_silence
from rawi.errors import BadAudioError, FfmpegRequiredError, InvalidInputError

needs_ffmpeg = pytest.mark.skipif(aio.ffmpeg_path() is None, reason="ffmpeg not installed")


def _tone(sr: int = 24000, seconds: float = 1.0, channels: int = 1) -> np.ndarray:
    t = np.arange(int(sr * seconds)) / sr
    x = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    return np.stack([x] * channels, axis=1) if channels > 1 else x


def _file(audio: np.ndarray, sr: int, fmt: str) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format=fmt)
    return buf.getvalue()


@pytest.mark.parametrize("fmt", ["WAV", "FLAC", "OGG"])
def test_decode_native_formats_resamples_to_16k(fmt: str) -> None:
    audio, sr = aio.decode(_file(_tone(), 24000, fmt), 16000)
    assert sr == 16000
    assert audio.dtype == np.float32
    assert abs(len(audio) - 16000) < 50


def test_decode_downmixes_stereo() -> None:
    audio, sr = aio.decode(_file(_tone(channels=2), 24000, "WAV"), None)
    assert sr == 24000 and audio.ndim == 1


def test_decode_empty_and_garbage(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(BadAudioError):
        aio.decode(b"")
    monkeypatch.setattr(aio, "ffmpeg_path", lambda: None)
    with pytest.raises(FfmpegRequiredError) as info:
        aio.decode(b"not audio at all" * 10)
    assert info.value.http_status == 415
    assert "ffmpeg" in (info.value.fix or "")


@needs_ffmpeg
def test_decode_garbage_with_ffmpeg() -> None:
    with pytest.raises(BadAudioError):
        aio.decode(b"not audio at all" * 10)


@pytest.mark.parametrize("fmt", ["wav", "flac", "pcm"])
def test_encode_native(fmt: str) -> None:
    data = aio.encode(_tone(), 24000, fmt)
    assert len(data) > 1000
    if fmt != "pcm":
        audio, sr = aio.decode(data, None)
        assert sr == 24000 and abs(len(audio) - 24000) < 10


def test_encode_unknown_and_missing_ffmpeg(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(InvalidInputError, match="Unsupported"):
        aio.encode(_tone(), 24000, "wma")
    monkeypatch.setattr(aio, "ffmpeg_path", lambda: None)
    with pytest.raises(InvalidInputError, match="ffmpeg"):
        aio.encode(_tone(), 24000, "mp3")


@needs_ffmpeg
@pytest.mark.parametrize("fmt", ["mp3", "opus", "aac"])
def test_encode_with_ffmpeg_round_trip(fmt: str) -> None:
    data = aio.encode(_tone(), 24000, fmt)
    audio, sr = aio.decode(data, 16000)
    assert sr == 16000 and len(audio) > 12000


def test_wav_header_is_44_bytes() -> None:
    h = aio.wav_header(24000)
    assert len(h) == 44 and h[:4] == b"RIFF" and h[8:12] == b"WAVE"


def test_trim_silence() -> None:
    sr = 16000
    silence = np.zeros(sr, dtype=np.float32)
    tone = _tone(sr, 1.0)
    trimmed = trim_silence(np.concatenate([silence, tone, silence]), sr)
    assert sr - 100 <= len(trimmed) <= sr + int(0.4 * sr)
    assert is_silent(silence)
    assert not is_silent(tone)
    assert len(trim_silence(silence, sr)) == sr  # all silence: unchanged
