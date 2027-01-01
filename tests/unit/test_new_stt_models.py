"""Fast tests for EgyTalk-AURA-v1 and Cohere Transcribe 2 / 2 Nano (no torch, no weights)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rawi.engines.factory import engine_class
from rawi.engines.stt import cohere2, torch_base
from rawi.engines.stt.cohere2 import Cohere2AsrEngine
from rawi.engines.stt.gemma4_aura import EgyTalkAuraEngine, parse_answer
from rawi.errors import (
    DependencyVersionError,
    InvalidInputError,
    MissingExtraError,
    ModelNotPulledError,
)
from rawi.registry.manifest import EXTRA_MODULES, Registry

REG = Registry.load()
SR = 16000
MODELS = {
    "egytalk-aura": EgyTalkAuraEngine,
    "cohere-transcribe-2": Cohere2AsrEngine,
    "cohere-transcribe-2-nano": Cohere2AsrEngine,
}
COHERE2 = ["cohere-transcribe-2", "cohere-transcribe-2-nano"]

ANSWER = {
    "transcription": {"text": "Speaker 1: ازيك\nSpeaker 2: الحمد لله"},
    "audio_analysis": {
        "speaker_count": 2,
        "speakers": [
            {"speaker_id": "speaker_1", "gender": "female", "emotion": "happy"},
            {"speaker_id": "speaker_2", "gender": "male", "emotion": "neutral"},
        ],
        "overlapping_speech": False,
        "noise": [],
        "code_switching": False,
    },
}


def _speech(seconds: float = 1.0) -> np.ndarray:
    rng = np.random.default_rng(0)
    return (0.3 * rng.standard_normal(int(seconds * SR))).astype(np.float32)


@pytest.fixture
def versions_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cohere2, "installed_transformers", lambda: "5.27.0")


@pytest.mark.parametrize("name", sorted(MODELS))
def test_manifest_entries(name: str) -> None:
    spec = REG.get(name)
    cls = MODELS[name]
    assert spec.task == "stt" and engine_class(spec.engine) is cls
    assert re.fullmatch(r"[0-9a-f]{40}", spec.revision), "pin a commit SHA"
    assert spec.revision != "0" * 40, "resolve the placeholder SHA"
    assert spec.requires_extra == cls.EXTRA and spec.requires_extra in EXTRA_MODULES
    assert spec.license == "Apache-2.0" and not spec.gated and "ar" in spec.languages


def test_aura_pulls_its_remote_code_and_prompt() -> None:
    files = REG.get("egytalk-aura").files or []
    assert "modeling_gemma4_audio_fusion.py" in files and "prompt.txt" in files


@pytest.mark.parametrize("name", sorted(MODELS))
def test_missing_extra(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, versions_ok: None
) -> None:
    monkeypatch.setattr(torch_base, "extra_installed", lambda extra: False)
    spec = REG.get(name)
    with pytest.raises(MissingExtraError) as info:
        engine_class(spec.engine)(spec, tmp_path).load()
    assert info.value.fix == f'pip install "rawi-speech[{spec.requires_extra}]"'


@pytest.mark.parametrize("name", sorted(MODELS))
def test_old_transformers(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch_base, "extra_installed", lambda extra: True)
    monkeypatch.setattr(cohere2, "installed_transformers", lambda: "5.4.0")
    spec = REG.get(name)
    with pytest.raises(DependencyVersionError) as info:
        engine_class(spec.engine)(spec, tmp_path).load()
    assert info.value.fix is not None and info.value.fix.startswith(
        'pip install --upgrade "transformers>=5.'
    )


def test_transformers_at_least() -> None:
    assert cohere2.transformers_at_least((5, 17), "5.27.0")
    assert cohere2.transformers_at_least((5, 17), "5.17.0.dev0")
    assert not cohere2.transformers_at_least((5, 27), "5.26.1")
    assert not cohere2.transformers_at_least((5, 27), "garbage")


@pytest.mark.parametrize("name", sorted(MODELS))
def test_not_pulled(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, versions_ok: None
) -> None:
    monkeypatch.setattr(torch_base, "extra_installed", lambda extra: True)
    spec = REG.get(name)
    with pytest.raises(ModelNotPulledError):
        engine_class(spec.engine)(spec, tmp_path).load()


# ---- EgyTalk-AURA -------------------------------------------------------------------------


def test_parse_answer_plain_json() -> None:
    text, analysis = parse_answer(json.dumps(ANSWER, ensure_ascii=False))
    assert text == "Speaker 1: ازيك\nSpeaker 2: الحمد لله"
    assert analysis is not None and analysis["speaker_count"] == 2


def test_parse_answer_tolerates_fences_and_chatter() -> None:
    raw = "```json\n" + json.dumps(ANSWER, ensure_ascii=False) + "\n```"
    assert parse_answer(raw)[0].startswith("Speaker 1:")
    assert parse_answer("Here: " + json.dumps(ANSWER))[1] is not None


def test_parse_answer_falls_back_to_text() -> None:
    assert parse_answer("ازيك يا صاحبي") == ("ازيك يا صاحبي", None)
    assert parse_answer('{"transcription": "broken') == ('{"transcription": "broken', None)


class FakeAura(EgyTalkAuraEngine):
    def __init__(self, *args: Any, reply: str, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.reply = reply
        self.pieces: list[int] = []
        self.loaded = True

    def _generate(self, audio: np.ndarray, max_new_tokens: int) -> str:
        self.pieces.append(len(audio))
        return self.reply


def test_aura_returns_transcript_and_analysis(tmp_path: Path) -> None:
    e = FakeAura(REG.get("egytalk-aura"), tmp_path, reply=json.dumps(ANSWER))
    result = e.transcribe(_speech(), SR, language="ar")
    assert result.text.startswith("Speaker 1:") and result.language == "ar"
    assert result.analysis == [ANSWER["audio_analysis"]]


def test_aura_splits_at_30_seconds(tmp_path: Path) -> None:
    e = FakeAura(REG.get("egytalk-aura"), tmp_path, reply=json.dumps(ANSWER))
    result = e.transcribe(_speech(70), SR)
    assert len(e.pieces) >= 3 and all(n <= 30 * SR for n in e.pieces)
    assert result.analysis is not None and len(result.analysis) == len(e.pieces)


def test_aura_plain_text_answer_has_no_analysis(tmp_path: Path) -> None:
    e = FakeAura(REG.get("egytalk-aura"), tmp_path, reply="ازيك")
    result = e.transcribe(_speech(), SR)
    assert result.text == "ازيك" and result.analysis is None


def test_aura_is_arabic_only(tmp_path: Path) -> None:
    e = FakeAura(REG.get("egytalk-aura"), tmp_path, reply="")
    with pytest.raises(InvalidInputError):
        e.transcribe(_speech(), SR, language="en")


def test_aura_loads_bf16_on_cpu() -> None:
    assert REG.get("egytalk-aura").options.get("cpu_dtype") == "bfloat16"


# ---- Cohere Transcribe 2 ------------------------------------------------------------------


class FakeCohere2(Cohere2AsrEngine):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.calls: list[tuple[int, str | None, str]] = []
        self.loaded = True

    def _generate(
        self, audio: np.ndarray, language: str | None, mode: str, max_new_tokens: int
    ) -> str:
        self.calls.append((len(audio), language, mode))
        return "مرحبا"


@pytest.mark.parametrize("name", COHERE2)
def test_cohere2_language_and_auto(name: str, tmp_path: Path) -> None:
    e = FakeCohere2(REG.get(name), tmp_path)
    assert e.transcribe(_speech(), SR, language="ar").text == "مرحبا"
    e.transcribe(_speech(), SR, language="auto")
    assert [c[1] for c in e.calls] == ["ar", None]


@pytest.mark.parametrize("name", COHERE2)
def test_cohere2_transcript_mode(name: str, tmp_path: Path) -> None:
    e = FakeCohere2(REG.get(name), tmp_path)
    e.transcribe(_speech(), SR, transcript_mode="clean")
    assert e.calls[-1][2] == "clean"
    with pytest.raises(InvalidInputError):
        e.transcribe(_speech(), SR, transcript_mode="tidy")


@pytest.mark.parametrize("name", COHERE2)
def test_cohere2_rejects_unsupported_language(name: str, tmp_path: Path) -> None:
    e = FakeCohere2(REG.get(name), tmp_path)
    with pytest.raises(InvalidInputError):
        e.transcribe(_speech(), SR, language="tr")


@pytest.mark.parametrize("name", COHERE2)
def test_cohere2_splits_long_audio(name: str, tmp_path: Path) -> None:
    e = FakeCohere2(REG.get(name), tmp_path)
    e.transcribe(_speech(80), SR)
    assert len(e.calls) >= 3 and all(n <= 35 * SR for n, _, _ in e.calls)
