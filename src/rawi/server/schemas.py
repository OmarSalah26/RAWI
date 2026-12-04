"""Request bodies (OpenAI-compatible where applicable)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class SpeechRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")  # tolerate newer OpenAI fields (e.g. instructions)

    model: str = "tts-1"
    input: str = Field(min_length=1, max_length=20000)
    voice: str | None = None
    response_format: str = "wav"
    speed: float = 1.0
    # Streaming is opt-in: "stream": true sends raw audio chunks as they are generated,
    # "stream_format": "sse" sends OpenAI's speech.audio.delta / speech.audio.done events.
    stream: bool = False
    stream_format: Literal["audio", "sse"] | None = None
    keep_alive: str | float | None = None
    # Rawi extras
    pitch_shift: float = 0.0
    pitch_range: float = 1.0


class NameRequest(BaseModel):
    name: str = Field(min_length=1)
    model: str | None = None  # Ollama clients sometimes send "model"


class PullRequest(NameRequest):
    stream: bool = True
