"""rawi.extras: reading an extra's requirements and installing them (no real installs here)."""

from __future__ import annotations

import sys
from typing import Any

import pytest

from rawi import extras
from rawi.errors import InstallError


def test_extra_requirements_reads_package_metadata() -> None:
    reqs = extras.extra_requirements("qwen")
    assert {"torch>=2.4", "transformers>=5.13.0", "accelerate>=1.0"} <= set(reqs)
    assert not any(";" in r for r in reqs), "markers must be stripped"
    assert not any(r.startswith("typer") for r in reqs), "base dependencies are not part of it"


def test_unknown_extra() -> None:
    with pytest.raises(InstallError, match="no optional dependency group named 'nope'"):
        extras.extra_requirements("nope")


def test_missing_requirements_checks_versions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(extras, "extra_requirements", lambda extra: ["torch>=2.4", "foo>=1.0"])
    versions = {"torch": "2.5.0", "foo": "0.9"}
    monkeypatch.setattr(extras, "_installed_version", versions.get)
    assert extras.missing_requirements("x") == ["foo>=1.0"]  # too old
    versions["foo"] = "1.2"
    assert extras.missing_requirements("x") == []
    del versions["torch"]
    assert extras.missing_requirements("x") == ["torch>=2.4"]  # not installed


def test_install_command_prefers_uv(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(extras.shutil, "which", lambda name: "/bin/uv")
    cmd = extras.install_command("qwen", ["torch>=2.4"])
    assert cmd == ["/bin/uv", "pip", "install", "--python", sys.executable, "torch>=2.4"]


def test_install_command_falls_back_to_pip(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(extras.shutil, "which", lambda name: None)
    monkeypatch.setattr(extras.importlib.util, "find_spec", lambda name: object())
    cmd = extras.install_command("qwen", ["torch>=2.4"])
    assert cmd == [sys.executable, "-m", "pip", "install", "torch>=2.4"]


def test_install_command_without_uv_or_pip(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(extras.shutil, "which", lambda name: None)
    monkeypatch.setattr(extras.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(InstallError) as exc:
        extras.install_command("qwen", ["torch>=2.4"])
    assert exc.value.fix and 'pip install "rawi-speech[qwen]"' in exc.value.fix


def test_install_failure_says_how_to_fix(monkeypatch: pytest.MonkeyPatch) -> None:
    class Done:
        returncode = 1

    monkeypatch.setattr(extras.shutil, "which", lambda name: "/bin/uv")
    monkeypatch.setattr(extras.subprocess, "run", lambda cmd, check: Done())
    with pytest.raises(InstallError) as exc:
        extras.install("qwen", ["torch>=2.4"])
    assert "code 1" in exc.value.message
    assert exc.value.fix == 'pip install "rawi-speech[qwen]"'


def test_install_success(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Any] = []

    class Done:
        returncode = 0

    monkeypatch.setattr(extras.shutil, "which", lambda name: "/bin/uv")
    monkeypatch.setattr(extras.subprocess, "run", lambda cmd, check: calls.append(cmd) or Done())
    monkeypatch.setattr("rawi.registry.store.extra_installed", lambda extra: True)
    monkeypatch.setattr(extras, "missing_requirements", lambda extra: [])
    extras.install("qwen", ["torch>=2.4"])
    assert calls and calls[0][-1] == "torch>=2.4"
