from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from rawi.config import DEFAULT_PORT, Settings, config_file


def test_defaults(isolated_env: Path) -> None:
    s = Settings()
    assert s.host == "127.0.0.1"
    assert s.port == DEFAULT_PORT == 11435
    assert s.device == "auto"
    assert s.keep_alive == "5m"
    assert s.default_tts == "tiny-voca-ar"
    assert s.default_stt == "whisper-turbo"
    assert s.hf_token is None
    assert s.ollama_host == "http://localhost:11434"
    assert s.home_dir == isolated_env
    assert s.models_dir == isolated_env / "models"


def test_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAWI_PORT", "9000")
    monkeypatch.setenv("RAWI_DEVICE", "cpu")
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setenv("OLLAMA_HOST", "http://ollama:11434")
    s = Settings()
    assert s.port == 9000
    assert s.device == "cpu"
    assert s.hf_token == "hf_test"
    assert s.ollama_host == "http://ollama:11434"


def test_toml_is_read_and_env_wins(isolated_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_file().write_text('port = 12000\nlog_level = "DEBUG"\nmax_loaded_models = 5\n')
    s = Settings()
    assert (s.port, s.log_level, s.max_loaded_models) == (12000, "DEBUG", 5)

    monkeypatch.setenv("RAWI_PORT", "13000")
    s = Settings()
    assert s.port == 13000
    assert s.log_level == "DEBUG"


def test_invalid_values_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAWI_DEVICE", "cuda")
    with pytest.raises(ValidationError):
        Settings()


def test_empty_token_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "")
    monkeypatch.setenv("RAWI_API_KEY", "  ")
    s = Settings()
    assert s.hf_token is None and s.api_key is None
