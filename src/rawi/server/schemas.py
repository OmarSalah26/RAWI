"""Request bodies (OpenAI-compatible where applicable)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class SpeechRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")  # tolerate newer OpenAI fields (e.g. instructions)

    model: str = "tts-1"
    input: str = Field(min_length=1, max_length=20000)
    voice: str | None = None
    response_format: str = "wav"
    speed: float = 1.0
    stream: bool = False
    keep_alive: str | float | None = None
    # Rawi extras
    pitch_shift: float = 0.0
    pitch_range: float = 1.0


class NameRequest(BaseModel):
    name: str = Field(min_length=1)
    model: str | None = None  # Ollama clients sometimes send "model"


class PullRequest(NameRequest):
    stream: bool = True
