"""Energy-based trimming of leading and trailing silence (Silero VAD is a later stretch goal).

Speech models such as Cohere Transcribe hallucinate on silence, so we cut it off the ends.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt


def trim_silence(
    audio: npt.NDArray[np.float32],
    sample_rate: int,
    threshold_db: float = -40.0,
    frame_ms: float = 30.0,
    pad_ms: float = 150.0,
) -> npt.NDArray[np.float32]:
    """Drop frames quieter than ``threshold_db`` (relative to the loudest frame) at both ends.

    Keeps ``pad_ms`` of context around the speech. Returns the input unchanged when it is all
    silence (callers decide what an empty transcript means).
    """
    import numpy as np

    frame = max(1, int(sample_rate * frame_ms / 1000))
    n = len(audio) // frame
    if n == 0:
        return audio
    frames = audio[: n * frame].reshape(n, frame)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1)) + 1e-12
    db = 20 * np.log10(rms / rms.max())
    voiced = np.flatnonzero(db > threshold_db)
    if voiced.size == 0 or rms.max() < 1e-4:
        return audio
    pad = int(sample_rate * pad_ms / 1000)
    start = max(0, voiced[0] * frame - pad)
    end = min(len(audio), (voiced[-1] + 1) * frame + pad)
    return audio[start:end]


def is_silent(audio: npt.NDArray[np.float32], floor: float = 1e-4) -> bool:
    import numpy as np

    return audio.size == 0 or float(np.sqrt(np.mean(audio.astype(np.float64) ** 2))) < floor
