"""Settings: ``RAWI_*`` environment variables override ``~/.rawi/config.toml``.

Precedence (highest first): init kwargs, environment, config.toml, defaults.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)

DEFAULT_HOME = Path("~/.rawi")
DEFAULT_PORT = 11435  # Ollama uses 11434

Device = Literal["auto", "cpu", "mps"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


def rawi_home() -> Path:
    """Resolve ``RAWI_HOME`` without loading the full settings (needed to find config.toml)."""
    return Path(os.environ.get("RAWI_HOME", str(DEFAULT_HOME))).expanduser()


def config_file() -> Path:
    return rawi_home() / "config.toml"


class Settings(BaseSettings):
    """All runtime configuration. Field ``x`` maps to env var ``RAWI_X``."""

    model_config = SettingsConfigDict(
        env_prefix="RAWI_",
        extra="ignore",
        validate_default=True,
    )

    home: Path = Field(default=DEFAULT_HOME)
    host: str = "127.0.0.1"
    port: int = Field(default=DEFAULT_PORT, ge=1, le=65535)
    device: Device = "auto"
    keep_alive: str = "5m"
    max_loaded_models: int = Field(default=3, ge=1)
    default_tts: str = "tiny-voca-ar"
    default_stt: str = "whisper-turbo"
    api_key: str | None = None
    max_upload_mb: int = Field(default=100, ge=1)
    log_level: LogLevel = "INFO"
    threads: int = Field(default=0, ge=0)  # CPU threads per engine; 0 = auto
    num_parallel: int = Field(default=1, ge=1)  # concurrent requests per loaded model

    # Not RAWI_-prefixed: these follow the conventions of the tools they belong to.
    hf_token: str | None = Field(
        default=None, validation_alias=AliasChoices("HF_TOKEN", "hf_token")
    )
    ollama_host: str = Field(
        default="http://localhost:11434",
        validation_alias=AliasChoices("OLLAMA_HOST", "ollama_host"),
    )

    @field_validator("hf_token", "api_key", mode="before")
    @classmethod
    def _empty_is_none(cls, v: object) -> object:
        return None if isinstance(v, str) and not v.strip() else v

    @property
    def home_dir(self) -> Path:
        return self.home.expanduser()

    @property
    def models_dir(self) -> Path:
        return self.home_dir / "models"

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        toml = TomlConfigSettingsSource(settings_cls, toml_file=config_file())
        return (init_settings, env_settings, toml)


def get_settings() -> Settings:
    """Load settings fresh (cheap; callers that need a stable view should keep the instance)."""
    return Settings()
