"""Build the Egyptian espeak-ng fork that tiny-voca-neural Egyptian ships as source.

The model's Egyptian phonemizer (``arz_frontend``) drives a fork of espeak-ng with a Cairene
voice ``arz``; a stock espeak-ng gives worse phonemes. The fork is in the model repo as
``espeak-ng-arz.tar.gz`` (GPL-3.0, like espeak-ng). ``rawi pull`` unpacks it next to the model
and compiles it once with CMake; Rawi then runs the resulting ``espeak-ng`` binary as a separate
program (it is never linked into Rawi).

Layout inside the model folder::

    espeak-arz/            unpacked source (arz_frontend also reads its tools-arz/ lexicon)
    espeak-arz/build/      CMake build: src/espeak-ng and espeak-ng-data/
    espeak-arz/build.log   the compiler output, kept when the build fails

Needs CMake and a C compiler (macOS: ``xcode-select --install`` and ``brew install cmake``;
Debian/Ubuntu: ``sudo apt install cmake build-essential``). Windows is not supported yet.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

from rawi.errors import InstallError

log = logging.getLogger("rawi.engines.espeak_arz")

TARBALL = "espeak-ng-arz.tar.gz"
SOURCE_DIR = "espeak-arz"
CMAKE_FLAGS = (
    "-DCMAKE_BUILD_TYPE=Release",
    "-DUSE_LIBPCAUDIO=OFF",
    "-DUSE_LIBSONIC=OFF",
    "-DUSE_MBROLA=OFF",
)
INSTALL_HINT = (
    "macOS: xcode-select --install && brew install cmake; "
    "Debian/Ubuntu: sudo apt install cmake build-essential"
)


def build_root(model_dir: Path) -> Path:
    """The CMake build directory (what ``ARZ_ESPEAK_ROOT`` must point at)."""
    return model_dir / SOURCE_DIR / "build"


def binary(model_dir: Path) -> Path:
    return build_root(model_dir) / "src" / "espeak-ng"


def is_built(model_dir: Path) -> bool:
    exe = binary(model_dir)
    data = build_root(model_dir) / "espeak-ng-data"
    return exe.is_file() and os.access(exe, os.X_OK) and (data / "arz_dict").is_file()


def _extract(tarball: Path, dest: Path) -> None:
    """Unpack ``tarball`` into ``dest``, refusing links and paths that leave it."""
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    root = dest.resolve()
    with tarfile.open(tarball, "r:gz") as tf:
        members = []
        for m in tf.getmembers():
            target = (dest / m.name).resolve()
            if not target.is_relative_to(root) or m.isdev():
                raise InstallError(
                    f"{tarball.name} contains an unsafe path: {m.name}",
                    fix="Report this at https://github.com/OmarSalah26/RAWI/issues",
                )
            if (m.issym() or m.islnk()) and not (
                target.parent / m.linkname
            ).resolve().is_relative_to(root):
                raise InstallError(
                    f"{tarball.name} contains a link that leaves the folder: {m.name}",
                    fix="Report this at https://github.com/OmarSalah26/RAWI/issues",
                )
            members.append(m)
        if hasattr(tarfile, "tar_filter"):  # Python 3.11.4+
            tf.extractall(dest, members=members, filter="tar")
        else:
            tf.extractall(dest, members=members)  # members checked above
    # The archive may hold the source at its top level or inside one folder.
    entries = [p for p in dest.iterdir() if not p.name.startswith(".")]
    if not (dest / "CMakeLists.txt").is_file() and len(entries) == 1 and entries[0].is_dir():
        inner = entries[0]
        for child in inner.iterdir():
            child.rename(dest / child.name)
        inner.rmdir()


def ensure_built(model_dir: Path, name: str) -> Path:
    """Unpack and compile the fork if that has not been done yet. Returns the build root."""
    if is_built(model_dir):
        return build_root(model_dir)
    tarball = model_dir / TARBALL
    if not tarball.is_file():
        raise InstallError(
            f"{name} is missing {TARBALL}, the source of its Egyptian phonemizer.",
            fix=f"rawi rm {name} && rawi pull {name}",
        )
    if sys.platform == "win32":
        raise InstallError(
            f"{name} needs its espeak-ng fork compiled, which Rawi cannot do on Windows yet.",
            fix="Use WSL (Ubuntu) or macOS, or another model: rawi models -t tts",
        )
    cmake = shutil.which("cmake")
    if cmake is None:
        raise InstallError(
            f"{name} compiles its Egyptian phonemizer (an espeak-ng fork) once, which needs "
            "CMake and a C compiler.",
            fix=f"{INSTALL_HINT}; then: rawi pull {name}",
        )
    src = model_dir / SOURCE_DIR
    log.info("unpacking %s", tarball.name)
    _extract(tarball, src)
    logfile = model_dir / SOURCE_DIR / "build.log"
    jobs = str(min(8, os.cpu_count() or 2))
    steps = [
        [cmake, "-S", str(src), "-B", str(build_root(model_dir)), *CMAKE_FLAGS],
        [cmake, "--build", str(build_root(model_dir)), "-j", jobs],
    ]
    log.info("compiling the espeak-ng fork for %s (a minute or two, once)", name)
    with logfile.open("w", encoding="utf-8") as out:
        for cmd in steps:
            out.write("$ " + " ".join(cmd) + "\n")
            out.flush()
            result = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, check=False)
            if result.returncode != 0:
                tail = logfile.read_text(encoding="utf-8", errors="replace")[-1500:]
                log.error("espeak-ng build failed:\n%s", tail)
                raise InstallError(
                    f"Compiling the espeak-ng fork for {name} failed (log: {logfile}).",
                    fix=f"Install the build tools ({INSTALL_HINT}), then: rawi pull {name}",
                )
    if not is_built(model_dir):
        raise InstallError(
            f"The espeak-ng build for {name} finished without the arz voice (log: {logfile}).",
            fix=f"rawi rm {name} && rawi pull {name}",
        )
    return build_root(model_dir)
