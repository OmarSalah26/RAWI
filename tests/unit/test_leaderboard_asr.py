"""Fast tests for the STT engines added from the Open Universal Arabic ASR Leaderboard.

No torch and no weights: model calls are replaced by fakes.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rawi.engines.factory import engine_class
from rawi.engines.stt import cohere, torch_base
from rawi.engines.stt.audar import AudarEngine
from rawi.engines.stt.cohere import CohereAsrEngine
from rawi.engines.stt.faster_whisper import FasterWhisperEngine
from rawi.engines.stt.hf_ctc import HFCTCEngine
from rawi.engines.stt.qwen3 import Qwen3AsrEngine
from rawi.engines.stt.speechbrain_asr import SpeechBrainEngine, patch_hyperparams
from rawi.engines.stt.torch_base import TorchSTTEngine
from rawi.errors import InvalidInputError, MissingExtraError, ModelNotPulledError
from rawi.registry.manifest import EXTRA_MODULES, Registry
from rawi.vendor import sygma

REG = Registry.load()
SR = 16000
MODELS: dict[str, type] = {
    "whisper-large-v2": FasterWhisperEngine,
    "whisper-large-v1": FasterWhisperEngine,
    "qwen3-asr-0.6b": Qwen3AsrEngine,
    "cohere-transcribe": CohereAsrEngine,
    "sygma-ar": CohereAsrEngine,
    "audar-turbo": AudarEngine,
    "audar-flash": AudarEngine,
    "hubert-ar": SpeechBrainEngine,
    "speechbrain-ar": SpeechBrainEngine,
    "w2v-bert-ar": HFCTCEngine,
    "wav2vec2-xlsr-ar": HFCTCEngine,
    "mms-1b-all": HFCTCEngine,
}
TORCH_ENGINES = sorted(n for n, cls in MODELS.items() if issubclass(cls, TorchSTTEngine))


def _speech(seconds: float = 1.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (0.3 * rng.standard_normal(int(seconds * SR))).astype(np.float32)


@pytest.mark.parametrize("name", sorted(MODELS))
def test_manifest_entries(name: str) -> None:
    spec = REG.get(name)
    assert spec.task == "stt" and engine_class(spec.engine) is MODELS[name]
    assert re.fullmatch(r"[0-9a-f]{40}", spec.revision), "pin a commit SHA"
    assert spec.license and spec.size_mb and spec.sample_rate == 16000
    assert "ar" in spec.languages
    if spec.requires_extra:
        assert spec.requires_extra in EXTRA_MODULES
    cls = MODELS[name]
    if issubclass(cls, TorchSTTEngine):
        assert spec.requires_extra == cls.EXTRA


def test_non_commercial_and_custom_licenses_are_flagged() -> None:
    assert REG.get("mms-1b-all").license == "CC-BY-NC-4.0"
    for name in ("audar-turbo", "audar-flash"):
        spec = REG.get(name)
        assert spec.license == "AudarAI-Open-1.0"
        assert "Custom license" in (spec.description_en or "")


@pytest.mark.parametrize("name", TORCH_ENGINES)
def test_missing_extra(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch_base, "extra_installed", lambda extra: False)
    spec = REG.get(name)
    with pytest.raises(MissingExtraError) as info:
        engine_class(spec.engine)(spec, tmp_path).load()
    assert info.value.fix == f'pip install "rawi[{spec.requires_extra}]"'


@pytest.mark.parametrize("name", TORCH_ENGINES)
def test_not_pulled(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch_base, "extra_installed", lambda extra: True)
    spec = REG.get(name)
    with pytest.raises(ModelNotPulledError):
        engine_class(spec.engine)(spec, tmp_path).load()


class FakeEngine(TorchSTTEngine):
    AUTO_LANGUAGE = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.calls: list[tuple[int, str | None]] = []

    def _transcribe_piece(
        self, audio: np.ndarray, language: str | None, opts: dict[str, Any]
    ) -> tuple[str, str | None]:
        self.calls.append((len(audio), language))
        return "مرحبا", "ar"


def _fake(tmp_path: Path, name: str = "audar-flash") -> FakeEngine:
    e = FakeEngine(REG.get(name), tmp_path)
    e.loaded = True
    return e


def test_long_audio_is_split_into_pieces(tmp_path: Path) -> None:
    e = _fake(tmp_path)
    result = e.transcribe(_speech(75), SR, language="ar")
    assert len(e.calls) >= 3 and all(n <= 30 * SR for n, _ in e.calls)
    assert result.text.split() == ["مرحبا"] * len(e.calls)
    assert result.duration_s == pytest.approx(75.0)


def test_auto_language_passes_none_and_reports_detected(tmp_path: Path) -> None:
    e = _fake(tmp_path)
    result = e.transcribe(_speech(), SR, language="auto")
    assert e.calls[0][1] is None and result.language == "ar"


def test_silence_gives_empty_text(tmp_path: Path) -> None:
    e = _fake(tmp_path)
    result = e.transcribe(np.zeros(SR, dtype=np.float32), SR)
    assert result.text == "" and e.calls == []


def test_unsupported_language(tmp_path: Path) -> None:
    e = _fake(tmp_path, "wav2vec2-xlsr-ar")
    with pytest.raises(InvalidInputError) as info:
        e.transcribe(_speech(), SR, language="fr")
    assert "--language" in (info.value.fix or "")


def test_audar_output_tag_is_stripped() -> None:
    from rawi.engines.stt.audar import parse_output

    assert parse_output("language Arabic<asr_text>مرحبا بكم") == ("مرحبا بكم", "Arabic")
    assert parse_output("language None<asr_text>") == ("", None)
    assert parse_output("مرحبا") == ("مرحبا", None)


def test_mms_picks_the_arabic_adapter(tmp_path: Path) -> None:
    assert HFCTCEngine(REG.get("mms-1b-all"), tmp_path).target_lang == "ara"
    assert HFCTCEngine(REG.get("wav2vec2-xlsr-ar"), tmp_path).target_lang is None
    assert "adapter.ara.safetensors" in (REG.get("mms-1b-all").files or [])


def test_speechbrain_hyperparams_patch(tmp_path: Path) -> None:
    text = (
        "wav2vec2: !new:speechbrain.lobes.models.huggingface_wav2vec.HuggingFaceWav2Vec2\n"
        "  source: asafaya/hubert-large-arabic-transcribe\n"
        "  output_norm: true\n"
        "  save_path: wav2vec2_checkpoint\n"
    )
    out = patch_hyperparams(text, tmp_path / "enc", tmp_path / "sb")
    assert "speechbrain.integrations.huggingface.wav2vec2.Wav2Vec2" in out
    assert f"  source: {tmp_path / 'enc'}" in out
    assert f"  save_path: {tmp_path / 'sb'}" in out
    assert "asafaya" not in out


def test_sygma_selection_prefers_longer_and_drops_loops() -> None:
    short = ("مرحبا بكم", -1.0)
    full = ("مرحبا بكم في راوي", -2.5)
    assert sygma.select_hypothesis([short, full]) == full[0]  # +2 words beats -1.5 log-prob
    loop = ("كلام " * 12, 0.0)
    assert sygma.is_degenerate(loop[0])
    assert sygma.select_hypothesis([loop, short]) == short[0]


def test_sygma_entry_uses_sygma_decoding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = REG.get("sygma-ar")
    assert spec.options["decoding"] == "sygma"
    assert spec.repo == REG.get("cohere-ar").repo
    e = CohereAsrEngine(spec, tmp_path)
    e.loaded = True
    used: list[str] = []
    monkeypatch.setattr(e, "_generate_nbest", lambda audio, lang: used.append("nbest") or "نص")
    monkeypatch.setattr(e, "_generate", lambda audio, lang, n: used.append("plain") or "نص")
    assert e.transcribe(_speech(2), SR).text == "نص"
    e.transcribe(_speech(40), SR)  # longer than 35 s: the model's own chunked decoding
    assert used == ["nbest", "plain"]
    assert cohere.SAMPLE_RATE == SR
