from __future__ import annotations

from pathlib import Path

import pytest

from rawi.errors import ManifestError, ModelNotFoundError
from rawi.registry.manifest import ModelRef, Registry, builtin_manifest

# Open Universal Arabic ASR Leaderboard additions (2026-12-04), in manifest order.
LEADERBOARD_ASR = [
    "whisper-large-v2",
    "whisper-large-v1",
    "qwen3-asr-0.6b",
    "cohere-transcribe",
    "sygma-ar",
    "audar-turbo",
    "audar-flash",
    "hubert-ar",
    "speechbrain-ar",
    "w2v-bert-ar",
    "wav2vec2-xlsr-ar",
    "mms-1b-all",
]


def test_builtin_manifest_is_valid() -> None:
    m = builtin_manifest()
    names = [s.name for s in m.models]
    assert names == [
        "tiny-voca-ar",
        "supertonic-3",
        "tiny-voca-ar-v2",
        "tiny-voca-saudi",
        "tiny-voca-ar-en",
        "chatterbox-ar",
        "lahgtna",
        "lahgtna-v0",
        "voxcpm2",
        "silma-tts",
        "habibi-msa",
        "habibi-egy",
        "habibi-irq",
        "habibi-mar",
        "habibi-alg",
        "nabra",
        "habibi",
        "habibi-sau",
        "habibi-uae",
        "arabic-f5",
        "xtts-v2",
        "fasih",
        "speecht5-ar",
        "omnivoice",
        "voxtral-tts",
        "higgs-tts-3",
        "fish-s2-pro",
        "moss-tts-nano",
        "whisper-turbo",
        "whisper-small",
        "whisper-large-v3",
        "whisper-medium",
        "cohere-ar",
        "qwen3-asr",
        "whisper-dialectal",
        *LEADERBOARD_ASR,
    ]
    assert m.default_tts == "tiny-voca-ar"
    assert m.default_stt == "whisper-turbo"


def test_builtin_facts() -> None:
    reg = Registry.load()
    tts = reg.get("tiny-voca-ar")
    assert tts.task == "tts"
    assert tts.sample_rate == 24000
    assert tts.default_voice == "0"
    assert "onnx/model.json" in (tts.files or [])
    assert tts.assets and tts.assets[0].unpack == "zip"
    cohere = reg.get("cohere-ar")
    assert cohere.gated and cohere.requires_extra == "cohere"
    assert reg.get("whisper-turbo").license == "MIT"


def test_builtin_revisions_are_pinned() -> None:
    import re

    for spec in builtin_manifest().models:
        assert re.fullmatch(r"[0-9a-f]{40}", spec.revision or ""), spec.name


def test_leaderboard_whisper_models() -> None:
    reg = Registry.load()
    for name in ("whisper-large-v3", "whisper-medium"):
        spec = reg.get(name)
        assert spec.task == "stt"
        assert spec.engine == "faster_whisper"
        assert not spec.gated
        assert "ar" in spec.languages
    assert "preprocessor_config.json" in (reg.get("whisper-large-v3").files or [])


def test_ref_parsing() -> None:
    assert ModelRef.parse("tiny-voca-ar") == ModelRef(name="tiny-voca-ar")
    assert ModelRef.parse("tiny-voca-ar:abc123") == ModelRef(name="tiny-voca-ar", revision="abc123")
    with pytest.raises(ModelNotFoundError):
        ModelRef.parse("tiny-voca-ar:")


def test_revision_override() -> None:
    reg = Registry.load()
    assert reg.get("tiny-voca-ar:main").revision == "main"
    assert reg.get("tiny-voca-ar").revision.startswith("a0123ed")


def test_unknown_name_suggests_close_matches() -> None:
    with pytest.raises(ModelNotFoundError) as info:
        Registry.load().get("whisper-trbo")
    assert "whisper-turbo" in info.value.suggestions
    assert info.value.fix == "rawi models available"


def test_local_manifest_overrides_and_extends(tmp_path: Path) -> None:
    local = tmp_path / "models.local.yaml"
    local.write_text(
        """
default_stt: my-whisper
models:
  - name: my-whisper
    task: stt
    engine: faster_whisper
    repo: someone/my-whisper-ct2
  - name: tiny-voca-ar
    task: tts
    engine: tiny_voca_onnx
    repo: oddadmix/tiny-voca-arabic
    revision: main
"""
    )
    reg = Registry.load(local)
    assert reg.default_stt == "my-whisper"
    assert reg.default_tts == "tiny-voca-ar"
    assert reg.get("my-whisper").repo == "someone/my-whisper-ct2"
    assert reg.get("tiny-voca-ar").revision == "main"
    assert len(reg.all()) == len(builtin_manifest().models) + 1


def test_missing_local_manifest_is_fine(tmp_path: Path) -> None:
    assert len(Registry.load(tmp_path / "nope.yaml").all()) == len(builtin_manifest().models)


@pytest.mark.parametrize(
    "body",
    [
        "models: [{name: x, task: video, engine: e, repo: a/b}]",  # bad task
        "models: [{name: x, task: tts, engine: e, repo: a/b, typo_field: 1}]",  # unknown key
        "models: [{name: x, task: tts, engine: e, repo: a/b,"
        " assets: [{url: u, sha256: bad, dest: d}]}]",
        "models: [{name: x, task: tts, engine: e, repo: a/b,"
        " assets: [{url: u, sha256: " + "0" * 64 + ", dest: ../escape}]}]",
        "models: [unclosed",
    ],
)
def test_invalid_local_manifest(tmp_path: Path, body: str) -> None:
    local = tmp_path / "models.local.yaml"
    local.write_text(body)
    with pytest.raises(ManifestError) as info:
        Registry.load(local)
    assert str(local) in info.value.message
