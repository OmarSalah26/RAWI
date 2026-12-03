"""Audio encoding. M2 has WAV only (stdlib); decoding and other formats arrive in M3."""

from __future__ import annotations

import io
import wave
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt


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
