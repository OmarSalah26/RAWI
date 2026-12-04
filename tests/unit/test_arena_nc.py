"""Fast tests for the non-commercial Arena models and their engines (no torch, no weights)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rawi.engines.factory import engine_class
from rawi.engines.tts import mlx_audio_engine, torch_base
from rawi.engines.tts.f5 import ARCHS, F5Engine, Reference
from rawi.engines.tts.mlx_audio_engine import MLXAudioEngine
from rawi.engines.tts.omnivoice_engine import VOICE_DESIGNS, OmniVoiceEngine
from rawi.engines.tts.speecht5 import SpeechT5Engine, strip_tashkeel
from rawi.engines.tts.xtts import XTTSEngine
from rawi.errors import InvalidInputError, MissingExtraError, ModelNotPulledError, RawiError
from rawi.registry.manifest import EXTRA_MODULES, Registry

REG = Registry.load()
NC = {
    "habibi": ("f5_tts", F5Engine),
    "habibi-sau": ("f5_tts", F5Engine),
    "habibi-uae": ("f5_tts", F5Engine),
    "arabic-f5": ("f5_tts", F5Engine),
    "xtts-v2": ("xtts", XTTSEngine),
    "fasih": ("xtts", XTTSEngine),
    "speecht5-ar": ("speecht5", SpeechT5Engine),
    "omnivoice": ("omnivoice", OmniVoiceEngine),
    "voxtral-tts": ("mlx_audio", MLXAudioEngine),
    "higgs-tts-3": ("mlx_audio", MLXAudioEngine),
    "fish-s2-pro": ("mlx_audio", MLXAudioEngine),
    "moss-tts-nano": ("mlx_audio", MLXAudioEngine),
}


@pytest.mark.parametrize("name", sorted(NC))
def test_manifest_entries(name: str) -> None:
    spec = REG.get(name)
    engine, cls = NC[name]
    assert spec.task == "tts" and spec.engine == engine
    assert engine_class(engine) is cls
    assert re.fullmatch(r"[0-9a-f]{40}", spec.revision), "pin a commit SHA"
    assert spec.license, "every Arena model states its license"
    assert spec.requires_extra in EXTRA_MODULES
    assert spec.requires_extra == cls.EXTRA
    assert "ar" in spec.languages and spec.voices and spec.sample_rate


@pytest.mark.parametrize("name", sorted(n for n in NC if NC[n][0] != "mlx_audio"))
def test_missing_extra(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch_base, "extra_installed", lambda extra: False)
    spec = REG.get(name)
    with pytest.raises(MissingExtraError) as info:
        engine_class(spec.engine)(spec, tmp_path).load()
    assert info.value.fix == f'pip install "rawi[{spec.requires_extra}]"'


@pytest.mark.parametrize("name", sorted(n for n in NC if NC[n][0] != "mlx_audio"))
def test_missing_files(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch_base, "extra_installed", lambda extra: True)
    spec = REG.get(name)
    with pytest.raises(ModelNotPulledError) as info:
        engine_class(spec.engine)(spec, tmp_path).load()
    assert info.value.fix == f"rawi pull {name}"


# ---- f5: per-voice references and the Arabic-F5 architecture ----------------------------


def test_habibi_voices_have_their_own_reference(tmp_path: Path) -> None:
    for name in ("habibi", "habibi-sau"):
        spec = REG.get(name)
        e = F5Engine(spec, tmp_path)
        dests = {a.dest: a.url.rsplit("/", 1)[-1] for a in spec.assets}
        seen = set()
        for v in e.voice_ids():
            ref = str(e.voice_opt("ref_audio", v))
            folder, file = ref.rsplit("/", 1)
            assert dests[folder] == file, (name, v)
            assert e.ref_text(v) and e.dialect(v)
            seen.add(ref)
        assert len(seen) == len(e.voice_ids())  # no two voices share a clip
    unified = F5Engine(REG.get("habibi"), tmp_path)
    assert unified.dialect("msa") == "MSA" and unified.dialect("egy") == "EGY"
    assert unified.dialect("najdi") == "SAU" and unified.dialect("nobody") == "MSA"
    assert len(unified.required_files()) == 3 + len(unified.voice_ids())


def test_arabic_f5_options() -> None:
    spec = REG.get("arabic-f5")
    assert spec.options["arch"] in ARCHS
    arch = ARCHS[str(spec.options["arch"])]
    assert arch["heads"] == 18 and arch["conv_layers"] == 8 and arch["text_mask_padding"] is False
    assert spec.options["tashkeel"] is True
    assert {a.dest for a in spec.assets} == {"vocos", "catt/ed_model"}


def test_reference_dataclass() -> None:
    ref = Reference(audio=np.zeros(10), text="مرحبا", dialect="MSA")
    assert ref.rms > 0 and ref.tensor is None


# ---- xtts --------------------------------------------------------------------------------


class FakeXtts:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.speaker_manager = type(
            "SM",
            (),
            {"speakers": {"Ana Florence": {"gpt_cond_latent": "g", "speaker_embedding": "s"}}},
        )()

    def inference(self, text: str, language: str, gpt: Any, spk: Any, **kw: Any) -> Any:
        self.calls.append(dict(text=text, language=language, gpt=gpt, spk=spk, **kw))
        return {"wav": [0.1] * 240}


def test_xtts_resolves_any_speaker_name(tmp_path: Path) -> None:
    e = XTTSEngine(REG.get("xtts-v2"), tmp_path)
    assert e.resolve_voice("female", []) == "Ana Florence"
    assert e.resolve_voice("Viktor Eka", []) == "Viktor Eka"  # any built-in speaker
    e._model = FakeXtts()
    assert e.conditioning("Ana Florence") == ("g", "s")
    with pytest.raises(InvalidInputError):
        e.conditioning("Nobody Here")
    fasih = XTTSEngine(REG.get("fasih"), tmp_path)
    assert fasih.resolve_voice("Viktor Eka", warnings := []) == "default"
    assert warnings  # unknown voice for a single-voice model
    assert tmp_path / "speaker_latents.pt" in fasih.required_files()
    assert tmp_path / "speakers_xtts.pth" in e.required_files()


# ---- speecht5 / omnivoice ----------------------------------------------------------------


def test_speecht5_text_and_files(tmp_path: Path) -> None:
    assert strip_tashkeel("مَرْحَبًا") == "مرحبا"
    e = SpeechT5Engine(REG.get("speecht5-ar"), tmp_path)
    assert e.prepare_text("السَّلَامُ") == "السلام"
    dests = {a.dest for a in REG.get("speecht5-ar").assets}
    for f in e.required_files():
        rel = f.relative_to(tmp_path)
        assert len(rel.parts) == 1 or rel.parts[0] in dests


def test_omnivoice_designs(tmp_path: Path) -> None:
    e = OmniVoiceEngine(REG.get("omnivoice"), tmp_path)
    assert e.instruct("female") == VOICE_DESIGNS["female"]
    assert e.resolve_voice("female, elderly, low pitch", []) == "female, elderly, low pitch"
    assert e.instruct("female, elderly, low pitch") == "female, elderly, low pitch"
    assert {v.id for v in REG.get("omnivoice").voices} == set(VOICE_DESIGNS)

    calls: list[dict[str, Any]] = []

    class Fake:
        def generate(self, **kw: Any) -> Any:
            calls.append(kw)
            return [np.full(100, 0.2, dtype=np.float32)]

    e._model = Fake()
    e.loaded = True
    e.synthesize("مرحبا", voice="deep", speed=1.2)
    assert calls[0]["instruct"] == VOICE_DESIGNS["deep"]
    assert calls[0]["language"] == "ar" and calls[0]["speed"] == pytest.approx(1.2)


# ---- mlx ---------------------------------------------------------------------------------


def test_mlx_refuses_other_platforms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mlx_audio_engine, "apple_silicon", lambda: False)
    with pytest.raises(RawiError) as info:
        MLXAudioEngine(REG.get("voxtral-tts"), tmp_path).load()
    assert "Apple Silicon" in info.value.message


class FakeResult:
    def __init__(self, n: int) -> None:
        self.audio = np.full(n, 0.3, dtype=np.float32)


class FakeMLX:
    sample_rate = 24000

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def generate(self, **kw: Any) -> Any:
        self.calls.append(kw)
        yield FakeResult(100)
        yield FakeResult(50)


def test_mlx_passes_voice_and_reference(tmp_path: Path) -> None:
    vox = MLXAudioEngine(REG.get("voxtral-tts"), tmp_path)
    vox._model = fake = FakeMLX()
    vox.loaded = True
    out = vox.synthesize("مرحبا")
    assert len(out.audio) == 150
    assert fake.calls[0]["voice"] == "ar_male" and fake.calls[0]["lang_code"] == "ar"
    assert "ref_audio" not in fake.calls[0]

    higgs = MLXAudioEngine(REG.get("higgs-tts-3"), tmp_path)
    higgs._model = fake = FakeMLX()
    higgs._model.preserve_ref_audio_path = True  # type: ignore[attr-defined]
    higgs.loaded = True
    higgs.synthesize("مرحبا", temperature=0.5)
    assert fake.calls[0]["ref_audio"] == str(tmp_path / "ref" / "MSA.mp3")
    assert fake.calls[0]["ref_text"].startswith("كان")
    assert fake.calls[0]["temperature"] == 0.5
    assert tmp_path / "ref" / "MSA.mp3" in higgs.required_files()
