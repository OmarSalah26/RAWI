"""masry-speech on the real VoxCPM 2 (``rawi[voxcpm]``, about 5 GB), checked with whisper-turbo.

The adapter is gated, so there are two tests: one always runs, with a stand-in adapter of the same
shape (new LoRA weights change nothing, so the base model must still speak); the other runs the
real adapter and needs ``HF_TOKEN`` with the terms accepted on the model page.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from rawi.audio.io import encode_wav
from rawi.engines.base import STTEngine, TTSEngine
from rawi.engines.factory import create_engine
from rawi.registry.manifest import Registry
from rawi.registry.store import Store, extra_installed
from rawi.text.metrics import cer

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not extra_installed("voxcpm"), reason='needs pip install "rawi-speech[voxcpm]"'
    ),
]

SENTENCE = "بص يا صاحبي، أهم حاجة في الدنيا دي إنك تكون راضي عن نفسك."
SPEC = Registry.load().get("masry-speech")


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> Store:
    return Store(tmp_path_factory.mktemp("models"), hf_token=os.environ.get("HF_TOKEN"))


@pytest.fixture(scope="module")
def stt(store: Store) -> Iterator[STTEngine]:
    local = store.pull(Registry.load().get("whisper-turbo"))
    engine = create_engine(local.spec, local.path, "cpu")
    assert isinstance(engine, STTEngine)
    yield engine
    engine.unload()


def _round_trip(path: Path, stt: STTEngine, label: str) -> None:
    tts = create_engine(SPEC, path, "cpu")
    assert isinstance(tts, TTSEngine)
    try:
        result = tts.synthesize(SENTENCE, seed=0)
    finally:
        tts.unload()
    assert result.sample_rate == 48000
    assert 1.0 < result.duration_s < 20.0
    assert float(np.abs(result.audio).max()) > 0.01
    text = stt.transcribe(result.audio, result.sample_rate, language="ar").text
    score = cer(SENTENCE, text)
    print(f"{label} → whisper-turbo: {text!r} CER={score:.3f}")
    assert score < 0.5, (text, score)  # Whisper writes dialect as MSA-ish text


def test_stand_in_adapter(store: Store, stt: STTEngine) -> None:
    import json

    from safetensors.torch import save_file
    from voxcpm import VoxCPM
    from voxcpm.model.voxcpm2 import LoRAConfig

    base = store.pull(Registry.load().get("voxcpm2"))
    voice = store.pull(Registry.load().get("tiny-voca-ar"))
    config = {"enable_lm": True, "enable_dit": True, "r": 32, "alpha": 32}
    d = store.path("masry-speech")
    (d / "audio_samples").mkdir(parents=True)
    (d / "lora_config.json").write_text(json.dumps({"lora_config": config}))
    (d / "text_normalizer.py").write_text(
        "class EgyptianTextNormalizer:\n"
        "    @classmethod\n"
        "    def normalize(cls, text, add_onset_buffer=False):\n"
        "        return text\n"
    )
    model = VoxCPM(
        str(base.path),
        zipenhancer_model_path=None,
        enable_denoiser=False,
        optimize=False,
        device="cpu",
        lora_config=LoRAConfig(**config),
    )
    state = {k: v.contiguous() for k, v in model.tts_model.get_lora_state_dict().items()}
    assert len(state) > 100
    save_file(state, str(d / "lora_weights.safetensors"))
    del model
    tiny = create_engine(voice.spec, voice.path, "cpu")
    assert isinstance(tiny, TTSEngine)
    clip = tiny.synthesize("مرحبا بكم في راوي، منصة الكلام العربي")
    wav = encode_wav(clip.audio, clip.sample_rate)
    (d / str(SPEC.options["ref_audio:masry"])).write_bytes(wav)
    _round_trip(d, stt, "masry-speech (stand-in adapter)")
    store.remove("masry-speech")


@pytest.mark.skipif(
    not os.environ.get("HF_TOKEN"), reason="needs HF_TOKEN with accepted Masry-Speech terms"
)
def test_real_adapter(store: Store, stt: STTEngine) -> None:
    local = store.pull(SPEC)
    _round_trip(local.path, stt, "masry-speech")
