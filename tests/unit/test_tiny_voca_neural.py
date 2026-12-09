"""Fast tests for tiny-voca-arz-en (tiny-voca-neural Egyptian) and its espeak-ng build step.

No weights, no compiler: the front end, the ONNX session and CMake are faked.
"""

from __future__ import annotations

import io
import re
import subprocess
import tarfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from rawi.engines.factory import engine_class
from rawi.engines.tts import espeak_arz
from rawi.engines.tts.tiny_voca_neural import TinyVocaNeuralEngine
from rawi.errors import InstallError, InvalidInputError, ModelNotPulledError
from rawi.registry.manifest import Registry

REG = Registry.load()
NAME = "tiny-voca-arz-en"


def _tarball(path: Path, members: dict[str, bytes], top: str = "") -> None:
    with tarfile.open(path, "w:gz") as tf:
        for name, data in members.items():
            info = tarfile.TarInfo(top + name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))


# ---- manifest -----------------------------------------------------------------------------


def test_manifest_entry() -> None:
    spec = REG.get(NAME)
    assert spec.task == "tts" and engine_class(spec.engine) is TinyVocaNeuralEngine
    assert re.fullmatch(r"[0-9a-f]{40}", spec.revision) and spec.revision != "0" * 40
    assert spec.sample_rate == 24000 and spec.license == "Apache-2.0" and not spec.requires_extra
    assert {v.name for v in spec.voices} == {"arzcs_female", "arzcs_male"}
    files = spec.files or []
    assert "espeak-ng-arz.tar.gz" in files and "code/tiny_voca/text.py" in files
    assert "egyptian" in spec.dialects and spec.languages == ["ar", "en"]


# ---- espeak-ng build ----------------------------------------------------------------------


def test_extract_flattens_one_top_folder(tmp_path: Path) -> None:
    tb = tmp_path / "src.tar.gz"
    _tarball(tb, {"CMakeLists.txt": b"x", "tools-arz/lexicon/ambiguous.tsv": b"y"}, "espeak-ng/")
    espeak_arz._extract(tb, tmp_path / "out")
    assert (tmp_path / "out" / "CMakeLists.txt").is_file()
    assert (tmp_path / "out" / "tools-arz" / "lexicon" / "ambiguous.tsv").is_file()


def test_extract_refuses_paths_outside(tmp_path: Path) -> None:
    tb = tmp_path / "evil.tar.gz"
    _tarball(tb, {"../escape.txt": b"x"})
    with pytest.raises(InstallError):
        espeak_arz._extract(tb, tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()


def test_build_needs_the_tarball(tmp_path: Path) -> None:
    with pytest.raises(InstallError) as info:
        espeak_arz.ensure_built(tmp_path, NAME)
    assert info.value.fix == f"rawi rm {NAME} && rawi pull {NAME}"


def test_build_needs_cmake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _tarball(tmp_path / espeak_arz.TARBALL, {"CMakeLists.txt": b"x"})
    monkeypatch.setattr(espeak_arz.sys, "platform", "linux")
    monkeypatch.setattr(espeak_arz.shutil, "which", lambda name: None)
    with pytest.raises(InstallError) as info:
        espeak_arz.ensure_built(tmp_path, NAME)
    assert "cmake" in (info.value.fix or "") and info.value.fix.endswith(f"rawi pull {NAME}")


def test_build_refuses_windows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _tarball(tmp_path / espeak_arz.TARBALL, {"CMakeLists.txt": b"x"})
    monkeypatch.setattr(espeak_arz.sys, "platform", "win32")
    with pytest.raises(InstallError):
        espeak_arz.ensure_built(tmp_path, NAME)


def _fake_cmake(calls: list[list[str]], fail: bool = False) -> Any:
    def run(cmd: list[str], **kw: Any) -> SimpleNamespace:
        calls.append(cmd)
        if "--build" in cmd and not fail:
            build = Path(cmd[cmd.index("--build") + 1])
            (build / "src").mkdir(parents=True, exist_ok=True)
            exe = build / "src" / "espeak-ng"
            exe.write_text("#!/bin/sh\n")
            exe.chmod(0o755)
            (build / "espeak-ng-data").mkdir(exist_ok=True)
            (build / "espeak-ng-data" / "arz_dict").write_bytes(b"d")
        return SimpleNamespace(returncode=1 if fail and "--build" in cmd else 0)

    return run


def test_build_runs_cmake_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _tarball(tmp_path / espeak_arz.TARBALL, {"CMakeLists.txt": b"x"})
    monkeypatch.setattr(espeak_arz.sys, "platform", "linux")
    monkeypatch.setattr(espeak_arz.shutil, "which", lambda name: "/usr/bin/cmake")
    calls: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _fake_cmake(calls))
    root = espeak_arz.ensure_built(tmp_path, NAME)
    assert root == tmp_path / "espeak-arz" / "build"
    assert calls[0][:3] == ["/usr/bin/cmake", "-S", str(tmp_path / "espeak-arz")]
    assert "-DUSE_MBROLA=OFF" in calls[0] and "--build" in calls[1]
    espeak_arz.ensure_built(tmp_path, NAME)  # already built: nothing runs
    assert len(calls) == 2


def test_build_failure_points_at_the_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _tarball(tmp_path / espeak_arz.TARBALL, {"CMakeLists.txt": b"x"})
    monkeypatch.setattr(espeak_arz.sys, "platform", "linux")
    monkeypatch.setattr(espeak_arz.shutil, "which", lambda name: "/usr/bin/cmake")
    monkeypatch.setattr(subprocess, "run", _fake_cmake([], fail=True))
    with pytest.raises(InstallError) as info:
        espeak_arz.ensure_built(tmp_path, NAME)
    assert "build.log" in info.value.message


def test_pull_compiles_through_after_pull(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Path] = []
    monkeypatch.setattr(espeak_arz, "ensure_built", lambda d, name: seen.append(d))
    TinyVocaNeuralEngine.after_pull(REG.get(NAME), tmp_path)
    assert seen == [tmp_path]


# ---- engine -------------------------------------------------------------------------------


def test_load_needs_the_pulled_files(tmp_path: Path) -> None:
    with pytest.raises(ModelNotPulledError):
        TinyVocaNeuralEngine(REG.get(NAME), tmp_path).load()


class FakePhones(SimpleNamespace):
    def __len__(self) -> int:
        return len(self.ids)


class FakeFront:
    class NothingToPronounce(ValueError):
        pass

    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None]] = []

    def passage_addressee(self, text: str) -> str | None:
        return "f" if "يا مريم" in text else None

    def sentence_addressee(self, text: str) -> str | None:
        return "f" if "يا مريم" in text else None

    def phonemize(self, text: str, addressee: str | None = None) -> Any:
        self.calls.append((text, addressee))
        return FakePhones(ids=(1, 40, 41, 2), stress=(0, 1, 0, 0), optional=())


class FakeSession:
    def __init__(self) -> None:
        self.feeds: list[dict[str, np.ndarray]] = []

    def run(self, _outputs: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.feeds.append(feed)
        return [np.full((1, 2400), 0.1, dtype=np.float32), np.ones((1, 4), dtype=np.int64)]


def _engine(tmp_path: Path) -> tuple[TinyVocaNeuralEngine, FakeFront, FakeSession]:
    e = TinyVocaNeuralEngine(REG.get(NAME), tmp_path)
    front, session = FakeFront(), FakeSession()
    e._front, e._session, e.loaded = front, session, True
    return e, front, session


def test_synthesize_feeds_the_onnx_contract(tmp_path: Path) -> None:
    e, front, session = _engine(tmp_path)
    result = e.synthesize("الـ meeting بتاع الـ team على Zoom. وبعدين نتكلم")
    assert result.sample_rate == 24000 and result.audio.size > 0
    assert len(session.feeds) == 2  # two sentences
    feed = session.feeds[0]
    assert set(feed) == {"tokens", "stress", "voice", "speed"}
    assert feed["voice"].tolist() == [1]  # default voice: arzcs_female
    assert front.calls[1][0].endswith(".")  # a final mark is added


def test_voice_by_name_and_speed(tmp_path: Path) -> None:
    e, _front, session = _engine(tmp_path)
    e.synthesize("ازيك يا صاحبي", voice="arzcs_male", speed=1.2)
    assert session.feeds[0]["voice"].tolist() == [0]
    assert session.feeds[0]["speed"].tolist() == pytest.approx([1.2])


def test_passage_addressee_carries_over(tmp_path: Path) -> None:
    e, front, _session = _engine(tmp_path)
    e.synthesize("يا مريم، تعالي. عايز أقولك حاجة.")
    assert front.calls[0][1] is None  # the sentence has its own cue
    assert front.calls[1][1] == "f"  # the next one borrows the passage's


def test_pitch_is_ignored_with_a_warning(tmp_path: Path) -> None:
    e, _front, _session = _engine(tmp_path)
    result = e.synthesize("ازيك", pitch_shift=2.0)
    assert any("pitch" in w for w in result.warnings)


def test_rejects_text_with_nothing_to_read(tmp_path: Path) -> None:
    e, _front, _session = _engine(tmp_path)
    with pytest.raises(InvalidInputError):
        e.synthesize("🙂 !!")
