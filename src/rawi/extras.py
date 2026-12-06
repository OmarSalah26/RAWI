"""Install a model's optional dependencies (an "extra") into the running Python environment.

The requirements come from Rawi's own package metadata (the ``[project.optional-dependencies]``
of ``pyproject.toml``), so this stays correct when extras change. Only the extra's packages are
installed, never ``rawi-speech`` itself: a development (editable) install is left as it is.

Used by the CLI only. The server never installs packages because of an HTTP request.

``packaging`` (requirement and marker parsing) is always installed: ``huggingface_hub``, a base
dependency, requires it.
"""

from __future__ import annotations

import importlib
import importlib.util
import shlex
import shutil
import subprocess
import sys
from importlib import metadata

from rawi.errors import InstallError

DIST = "rawi-speech"


def manual_fix(extra: str) -> str:
    return f'pip install "{DIST}[{extra}]"'


def extra_requirements(extra: str) -> list[str]:
    """The requirements an extra adds on this platform, without markers (e.g. ``torch>=2.4``)."""
    from packaging.requirements import Requirement

    try:
        meta = metadata.metadata(DIST)
        raw = metadata.requires(DIST) or []
    except metadata.PackageNotFoundError as exc:
        raise InstallError(
            f"Cannot find the installed '{DIST}' package to read its optional dependencies.",
            fix=manual_fix(extra),
        ) from exc
    if extra not in (meta.get_all("Provides-Extra") or []):
        raise InstallError(
            f"Rawi has no optional dependency group named '{extra}'.",
            fix="pip install --upgrade rawi-speech",
        )
    found: list[str] = []
    for line in raw:
        req = Requirement(line)
        if req.marker is None:
            continue  # a base dependency, already installed
        # Part of this extra only if the marker holds with the extra and not without it.
        if req.marker.evaluate({"extra": extra}) and not req.marker.evaluate({"extra": ""}):
            req.marker = None
            if str(req) not in found:
                found.append(str(req))
    if not found:
        raise InstallError(
            f"The '{extra}' dependencies are not available on this platform "
            f"({sys.platform}, Python {sys.version_info.major}.{sys.version_info.minor}).",
            fix="Pick another model: rawi models available",
        )
    return found


def _installed_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def missing_requirements(extra: str) -> list[str]:
    """The extra's requirements that are not installed, or installed in a version that's too old."""
    from packaging.requirements import Requirement

    missing = []
    for line in extra_requirements(extra):
        req = Requirement(line)
        version = _installed_version(req.name)
        if version is None or not req.specifier.contains(version, prereleases=True):
            missing.append(line)
    return missing


def install_command(extra: str, requirements: list[str]) -> list[str]:
    """The command that installs ``requirements`` into this interpreter: uv if found, else pip."""
    uv = shutil.which("uv")
    if uv:
        # --python targets the environment Rawi runs in (a venv, a `uv tool` env, ...).
        return [uv, "pip", "install", "--python", sys.executable, *requirements]
    if importlib.util.find_spec("pip") is not None:
        return [sys.executable, "-m", "pip", "install", *requirements]
    raise InstallError(
        "Neither uv nor pip is available to install packages into this environment.",
        fix=f"Install uv (https://docs.astral.sh/uv/) and retry, or run: {manual_fix(extra)}",
    )


def install(extra: str, requirements: list[str]) -> None:
    """Run the install command (its output goes straight to the terminal) and check the result."""
    from rawi.registry.store import extra_installed

    cmd = install_command(extra, requirements)
    code = subprocess.run(cmd, check=False).returncode
    if code != 0:
        raise InstallError(
            f"Installing the '{extra}' dependencies failed ({shlex.join(cmd[:3])} exited with "
            f"code {code}). See the output above.",
            fix=manual_fix(extra),
        )
    importlib.invalidate_caches()  # let this process see the packages it just installed
    if not extra_installed(extra) or missing_requirements(extra):
        raise InstallError(
            f"The '{extra}' dependencies were installed but this Python can't use them yet.",
            fix="Run the same rawi command again",
        )
