from __future__ import annotations

import io
import wave

import numpy as np

from rawi.audio.io import encode_wav, to_pcm16


def test_encode_wav_header_and_length() -> None:
    audio = np.sin(np.linspace(0, 100, 24000)).astype(np.float32) * 0.5
    data = encode_wav(audio, 24000)
    with wave.open(io.BytesIO(data)) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 24000)
        assert w.getnframes() == 24000


def test_pcm16_clips_and_removes_nan() -> None:
    pcm = np.frombuffer(to_pcm16(np.array([2.0, -2.0, np.nan], dtype=np.float32)), "<i2")
    assert pcm.tolist() == [32767, -32767, 0]
