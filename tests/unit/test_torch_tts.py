"""Fast tests for the PyTorch TTS engines (no torch, no weights: models are faked)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rawi.engines.factory import engine_class
from rawi.engines.tts import f5, kokoro_engine, torch_base
from rawi.engines.tts.chatterbox import ChatterboxEngine
from rawi.engines.tts.f5 import F5Engine, format_text, frames_for, piece_budget
from rawi.engines.tts.kokoro_engine import KokoroEngine, clean_phonemes, is_diacritized
from rawi.engines.tts.masry_speech import MasrySpeechEngine
from rawi.engines.tts.torch_base import TorchTTSEngine, as_mono_float, limit
from rawi.engines.tts.voxcpm import VOICE_DESIGNS, VoxCPMEngine
from rawi.errors import InvalidInputError, MissingExtraError, ModelNotPulledError
from rawi.registry.manifest import EXTRA_MODULES, ModelSpec, Registry

REG = Registry.load()
ARENA = {
    "chatterbox-ar": ("chatterbox", ChatterboxEngine),
    "lahgtna": ("chatterbox", ChatterboxEngine),
    "lahgtna-v0": ("chatterbox", ChatterboxEngine),
    "voxcpm2": ("voxcpm", VoxCPMEngine),
    "masry-speech": ("masry_speech", MasrySpeechEngine),
    "silma-tts": ("f5_tts", F5Engine),
    "habibi-msa": ("f5_tts", F5Engine),
    "habibi-egy": ("f5_tts", F5Engine),
    "habibi-irq": ("f5_tts", F5Engine),
    "habibi-mar": ("f5_tts", F5Engine),
    "habibi-alg": ("f5_tts", F5Engine),
    "nabra": ("kokoro", KokoroEngine),
}


@pytest.mark.parametrize("name", sorted(ARENA))
def test_manifest_entries(name: str) -> None:
    spec = REG.get(name)
    engine, cls = ARENA[name]
    assert spec.task == "tts" and spec.engine == engine
    assert engine_class(engine) is cls
    assert re.fullmatch(r"[0-9a-f]{40}", spec.revision), "pin a commit SHA"
    assert spec.license in ("MIT", "Apache-2.0")
    assert spec.requires_extra in EXTRA_MODULES
    assert spec.requires_extra == cls.EXTRA
    assert "ar" in spec.languages and spec.voices and spec.sample_rate


@pytest.mark.parametrize("name", sorted(ARENA))
def test_missing_extra(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch_base, "extra_installed", lambda extra: False)
    spec = REG.get(name)
    with pytest.raises(MissingExtraError) as info:
        engine_class(spec.engine)(spec, tmp_path).load()
    assert info.value.fix == f'pip install "rawi-speech[{spec.requires_extra}]"'


@pytest.mark.parametrize("name", sorted(ARENA))
def test_missing_files(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch_base, "extra_installed", lambda extra: True)
    spec = REG.get(name)
    with pytest.raises(ModelNotPulledError) as info:
        engine_class(spec.engine)(spec, tmp_path).load()
    assert info.value.fix == f"rawi pull {name}"


def test_f5_assets_land_where_the_engine_looks() -> None:
    for name in ("silma-tts", "habibi-msa", "habibi-alg"):
        spec = REG.get(name)
        dests = {a.dest: a.url.rsplit("/", 1)[-1] for a in spec.assets}
        ref = str(spec.options["ref_audio"])
        assert ref == f"ref/{dests['ref']}"
        assert dests["vocos"] == "pytorch_model.bin"
        assert spec.options.get("ref_text")


# ---- shared base ------------------------------------------------------------------------


class FakeEngine(TorchTTSEngine):
    MAX_PIECE = 20

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.calls: list[tuple[str, str, float]] = []

    def _load_model(self, device: str) -> None:
        pass

    def _unload_model(self) -> None:
        pass

    def _generate(self, piece: str, voice: str, speed: float, opts: dict[str, Any]) -> Any:
        self.calls.append((piece, voice, speed))
        return np.full(100, 0.5, dtype=np.float32)


def _fake(tmp_path: Path) -> FakeEngine:
    spec = ModelSpec(
        name="fake",
        task="tts",
        engine="fake",
        repo="me/fake",
        voices=[{"id": "a", "name": "alpha"}, {"id": "b", "name": "beta"}],  # type: ignore[list-item]
        sample_rate=1000,
    )
    e = FakeEngine(spec, tmp_path)
    e.loaded = True
    return e


def test_base_splits_sentences_and_pieces(tmp_path: Path) -> None:
    e = _fake(tmp_path)
    chunks = list(e.synthesize_stream("مرحبا بكم. هذه جملة ثانية طويلة جدا جدا جدا", voice="beta"))
    assert len(chunks) == 2  # one result per sentence
    assert all(c.sample_rate == 1000 for c in chunks)
    assert all(len(p) <= 20 for p, _, _ in e.calls)
    assert {v for _, v, _ in e.calls} == {"b"}
    # the 150 ms sentence gap opens the next chunk, so nothing trails the last one; the two
    # budget pieces of the second sentence are joined with a 75 ms clause gap
    assert len(chunks[0].audio) == 100
    assert len(chunks[1].audio) == 150 + 100 + 75 + 100
    assert chunks[1].audio[0] == 0.0
    assert chunks[1].audio[-1] == pytest.approx(0.5)


def test_base_reads_numbers_and_warns(tmp_path: Path) -> None:
    e = _fake(tmp_path)
    result = e.synthesize("عندي 3 كتب", voice="nobody", speed=1.5)
    assert not any(ch.isdigit() for p, _, _ in e.calls for ch in p)
    assert any("unknown voice" in w for w in result.warnings)
    assert any("does not support speed" in w for w in result.warnings)
    assert all(s == 1.0 for _, _, s in e.calls)


def test_base_rejects_bad_input(tmp_path: Path) -> None:
    e = _fake(tmp_path)
    with pytest.raises(InvalidInputError):
        e.synthesize("   ")
    with pytest.raises(InvalidInputError):
        e.synthesize("مرحبا", speed=5.0)


def test_helpers() -> None:
    assert as_mono_float(np.ones((1, 4))).shape == (4,)
    assert as_mono_float(np.ones((2, 4))).shape == (4,)
    assert float(np.abs(limit(np.array([2.0, -1.0], dtype=np.float32))).max()) == pytest.approx(
        0.99
    )


# ---- chatterbox / voxcpm (fake models) --------------------------------------------------


class Recorder:
    def __init__(self) -> None:
        self.kwargs: list[dict[str, Any]] = []
        self.sr = 24000

    def generate(self, *args: Any, **kwargs: Any) -> Any:
        if args:
            kwargs["text"] = args[0]
        self.kwargs.append(kwargs)
        return np.zeros((1, 240), dtype=np.float32) + 0.1


def test_chatterbox_passes_manifest_options(tmp_path: Path) -> None:
    e = ChatterboxEngine(REG.get("chatterbox-ar"), tmp_path)
    assert e.t3_file() == "t3_mtl23ls_v3.safetensors"
    e._model = rec = Recorder()
    e.loaded = True
    e.synthesize("مرحبا")
    assert rec.kwargs[0]["language_id"] == "ar"
    assert rec.kwargs[0]["repetition_penalty"] == pytest.approx(1.2)
    e.synthesize("مرحبا", repetition_penalty=1.5)
    assert rec.kwargs[1]["repetition_penalty"] == pytest.approx(1.5)
    lah = ChatterboxEngine(REG.get("lahgtna"), tmp_path)
    assert lah.t3_file() == "t3_mtl23ls_v2.safetensors"


def test_voxcpm_voice_designs(tmp_path: Path) -> None:
    e = VoxCPMEngine(REG.get("voxcpm2"), tmp_path)
    e._model = rec = Recorder()
    e.loaded = True
    e.synthesize("مرحبا", voice="female")
    assert rec.kwargs[0]["text"].startswith(VOICE_DESIGNS["female"])
    e.synthesize("مرحبا", voice="(An old man, slow voice)")
    assert rec.kwargs[1]["text"].startswith("(An old man, slow voice)")
    e.synthesize("مرحبا")
    assert rec.kwargs[2]["text"].startswith(VOICE_DESIGNS["male"])


# ---- f5 / kokoro helpers ----------------------------------------------------------------


def test_f5_text_format() -> None:
    assert format_text("مرحبا.", "كيف حالك", "EGY") == "⑥〈مرحبا. كيف حالك〉"
    assert format_text("hello", "world", None) == "hello world"
    assert f5.DIALECT_IDS["MSA"] == "①"


def test_f5_budget_and_frames() -> None:
    ref = "كلمة " * 20  # 180 bytes
    assert piece_budget(ref, 10.0) == int(180 / 10 * 12)
    assert piece_budget(ref, 30.0) >= 60  # long clips still get a usable budget
    assert frames_for(100, ref, "نص قصير جدا للتجربة", 1.0) > 100
    short = frames_for(100, ref, "لا", 1.0)  # under 10 bytes: slowed down like the reference
    assert short > 100


def test_kokoro_front_end() -> None:
    assert clean_phonemes("ʔarr.ˈa.ʤul.") == "ʔarrˈaʤul."
    assert clean_phonemes("sˤabaːħ") == "sabaːħ"
    assert kokoro_engine.normalize_text("مرحبا [12] hello  بك") == "مرحبا بك"
    assert is_diacritized("مَرْحَبًا بِكَ")
    assert not is_diacritized("مرحبا بك")


def test_kokoro_measures_phonemes(tmp_path: Path) -> None:
    e = KokoroEngine(REG.get("nabra"), tmp_path)
    e._g2p = lambda text: ("m.ar.ħaba", None)
    assert e.measure("مرحبا") == len("marħaba")
    assert e.measure("   ") is None


def test_kokoro_renames_parametrized_weight_norm() -> None:
    state = {
        "decoder": {
            "module.a.parametrizations.weight.original0": 1,
            "module.a.parametrizations.weight.original1": 2,
            "module.a.bias": 3,
        },
        "bert": {"x": 4},
    }
    out, changed = kokoro_engine.legacy_weight_norm(state)
    assert changed
    assert out["decoder"] == {"module.a.weight_g": 1, "module.a.weight_v": 2, "module.a.bias": 3}
    assert out["bert"] == {"x": 4}
    assert kokoro_engine.legacy_weight_norm({"bert": {"x": 1}})[1] is False


def test_base_streams_clauses_but_synthesize_keeps_sentences(tmp_path: Path) -> None:
    long = "ذهبنا إلى السوق في الصباح الباكر، واشترينا خبزا وجبنا، ثم عدنا إلى البيت."

    class Roomy(FakeEngine):
        MAX_PIECE = 300

    e = Roomy(_fake(tmp_path).spec, tmp_path)
    e.loaded = True
    chunks = list(e.synthesize_stream(long))
    assert len(chunks) == 3 and len(e.calls) == 3  # one chunk per clause
    e.calls.clear()
    whole = e.synthesize(long)
    assert len(e.calls) == 1  # the whole sentence in one model call
    assert len(whole.audio) == 100
