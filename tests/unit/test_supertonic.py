from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rawi.engines.factory import create_engine, engine_class
from rawi.engines.tts.supertonic import MAX_CHARS, SupertonicEngine
from rawi.errors import InvalidInputError, ModelNotPulledError
from rawi.registry.manifest import Registry
from rawi.vendor.supertonic.text import UnicodeProcessor, get_latent_mask, load_voice_style

SPEC = Registry.load().get("supertonic-3")
CHUNK = 512 * 6  # base_chunk_size * chunk_compress_factor


def test_factory_resolves_lazily() -> None:
    assert engine_class("supertonic_onnx") is SupertonicEngine


def test_manifest_entry() -> None:
    assert SPEC.task == "tts"
    assert SPEC.sample_rate == 44100
    assert not SPEC.gated
    assert SPEC.default_voice == "M1"
    assert len(SPEC.voices) == 10
    assert "ar" in SPEC.languages
    assert "voice_styles/*.json" in (SPEC.files or [])


@pytest.fixture
def indexer(tmp_path: Path) -> Path:
    path = tmp_path / "unicode_indexer.json"
    path.write_text(json.dumps(list(range(65536))))  # identity: id == code point
    return path


def test_front_end_tags_and_ids(indexer: Path) -> None:
    front = UnicodeProcessor(str(indexer))
    ids, mask = front(["مرحبا"], ["ar"])
    text = "".join(chr(i) for i in ids[0])
    assert text.startswith("<ar>") and text.endswith(".</ar>")  # final period added
    assert mask.shape == (1, 1, ids.shape[1]) and mask.min() == 1.0
    with pytest.raises(ValueError):
        front(["hi"], ["xx"])


def test_latent_mask() -> None:
    mask = get_latent_mask(np.array([CHUNK + 1]), 512, 6)
    assert mask.shape == (1, 1, 2)


def test_voice_style_loader(tmp_path: Path) -> None:
    path = tmp_path / "M1.json"
    path.write_text(
        json.dumps(
            {
                "style_ttl": {"dims": [1, 2, 3], "data": [[[1, 2, 3], [4, 5, 6]]]},
                "style_dp": {"dims": [1, 1, 2], "data": [[[7, 8]]]},
            }
        )
    )
    ttl, dp = load_voice_style(str(path))
    assert ttl.shape == (1, 2, 3) and dp.shape == (1, 1, 2) and ttl.dtype == np.float32


def test_missing_files_mean_not_pulled(tmp_path: Path) -> None:
    engine = create_engine(SPEC, tmp_path)
    with pytest.raises(ModelNotPulledError):
        engine.load()


class FakeSessions:
    """Stand-ins for the four ONNX graphs; record what they were fed."""

    def __init__(self) -> None:
        self.texts: list[str] = []
        self.steps: list[float] = []
        self.speeds: list[float] = []

    def graph(self, name: str) -> Any:
        outer = self

        class G:
            def run(self, _outputs: Any, feeds: dict[str, Any]) -> list[Any]:
                return outer.run(name, feeds)

        return G()

    def run(self, name: str, feeds: dict[str, Any]) -> list[Any]:
        if name == "duration_predictor":
            ids = feeds["text_ids"]
            assert ids.dtype == np.int64 and feeds["text_mask"].dtype == np.float32
            self.texts.append("".join(chr(i) for i in ids[0]))
            return [np.array([0.02 * ids.shape[1]], dtype=np.float32)]
        if name == "text_encoder":
            return [np.zeros((1, 256, feeds["text_ids"].shape[1]), dtype=np.float32)]
        if name == "vector_estimator":
            xt = feeds["noisy_latent"]
            assert xt.shape[1] == 144 and xt.shape[2] == feeds["latent_mask"].shape[2]
            self.steps.append(float(feeds["current_step"][0]))
            return [xt * 0.5]
        if name == "vocoder":
            latent = feeds["latent"]
            return [np.full((1, latent.shape[2] * CHUNK), 0.25, dtype=np.float32)]
        raise AssertionError(name)


@pytest.fixture
def fakes() -> FakeSessions:
    return FakeSessions()


@pytest.fixture
def engine(tmp_path: Path, indexer: Path, fakes: FakeSessions) -> SupertonicEngine:
    styles = tmp_path / "voice_styles"
    styles.mkdir()
    for v in SPEC.voices:
        (styles / f"{v.id}.json").write_text(
            json.dumps(
                {
                    "style_ttl": {"dims": [1, 50, 256], "data": [0.0] * (50 * 256)},
                    "style_dp": {"dims": [1, 8, 16], "data": [0.0] * (8 * 16)},
                }
            )
        )
    e = SupertonicEngine(SPEC, tmp_path)
    e._sessions = {g: fakes.graph(g) for g in fakes_graphs()}
    e._front = UnicodeProcessor(str(indexer))
    e.loaded = True
    return e


def fakes_graphs() -> tuple[str, ...]:
    from rawi.engines.tts.supertonic import GRAPHS

    return GRAPHS


def test_synthesize_two_sentences_with_gap(engine: SupertonicEngine, fakes: FakeSessions) -> None:
    result = engine.synthesize("مرحبا بكم. كيف الحال؟", steps=3)
    assert result.sample_rate == 44100
    assert len(fakes.texts) == 2
    assert all(t.startswith("<ar>") for t in fakes.texts)
    assert fakes.steps == [0.0, 1.0, 2.0] * 2
    gap = result.audio[(result.audio == 0.0)]
    assert len(gap) == int(0.3 * 44100)  # one silence between the two chunks
    assert result.duration_s > 0.3


def test_audio_is_trimmed_to_predicted_duration(
    engine: SupertonicEngine, fakes: FakeSessions
) -> None:
    result = engine.synthesize("مرحبا", steps=1)
    n_ids = len(fakes.texts[0])
    expected = int(np.float32(0.02 * n_ids) / np.float32(1.05) * 44100)
    assert abs(len(result.audio) - expected) <= 1


def test_numbers_are_spelled_out(engine: SupertonicEngine, fakes: FakeSessions) -> None:
    engine.synthesize("نسبة الشباب 35%", steps=1)
    assert "35" not in fakes.texts[0]
    assert "خمسة وثلاثون" in fakes.texts[0]


def test_long_sentence_is_split(engine: SupertonicEngine, fakes: FakeSessions) -> None:
    text = " ".join(["كلمة"] * 150)  # ~750 characters, no punctuation
    engine.synthesize(text, steps=1)
    assert len(fakes.texts) >= 3
    assert all(len(t) <= MAX_CHARS + len("<ar>.</ar>") for t in fakes.texts)


def test_stream_yields_per_chunk(engine: SupertonicEngine) -> None:
    parts = list(engine.synthesize_stream("جملة أولى. جملة ثانية. جملة ثالثة.", steps=1))
    assert len(parts) == 3


def test_voice_selection_and_fallback(engine: SupertonicEngine) -> None:
    assert engine.synthesize("مرحبا", voice="F2", steps=1).warnings == []
    assert engine.synthesize("مرحبا", voice="female-3", steps=1).warnings == []
    result = engine.synthesize("مرحبا", voice="alloy", steps=1)
    assert any("unknown voice 'alloy'" in w for w in result.warnings)


def test_seed_makes_output_repeatable(engine: SupertonicEngine) -> None:
    a = engine.synthesize("مرحبا", steps=1, seed=7).audio
    b = engine.synthesize("مرحبا", steps=1, seed=7).audio
    assert np.array_equal(a, b)


def test_other_languages(engine: SupertonicEngine, fakes: FakeSessions) -> None:
    engine.synthesize("Hello there", language="en", steps=1)
    assert fakes.texts[0].startswith("<en>")


@pytest.mark.parametrize(
    ("text", "kwargs", "match"),
    [
        ("", {}, "empty"),
        ("hello", {}, "no Arabic text"),
        ("مرحبا", {"speed": 3.0}, "speed must be"),
        ("مرحبا", {"steps": 0}, "steps must be"),
        ("مرحبا", {"language": "xx"}, "does not support language"),
    ],
)
def test_input_validation(
    engine: SupertonicEngine, text: str, kwargs: dict[str, Any], match: str
) -> None:
    with pytest.raises(InvalidInputError, match=match):
        engine.synthesize(text, **kwargs)
