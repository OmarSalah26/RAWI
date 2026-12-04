"""Vendor the tiny-voca-arabic-code-switching front end into src/rawi/vendor/.

Copies, from the Hugging Face model repo at a pinned commit:
  code/dizione/            -> src/rawi/vendor/dizione/       (headers added, __main__.py left out)
  code/tiny_voca/text.py   -> src/rawi/vendor/tiny_voca_cs/  (headers + the "rawi patch" edits)
and checks that the patched front end has the fingerprint the ONNX model was trained with.

    uv run python scripts/vendor_tiny_voca_cs.py [--revision SHA]
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

REPO = "oddadmix/tiny-voca-arabic-code-switching"
ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "src" / "rawi" / "vendor"
SOURCE = f"https://huggingface.co/{REPO}"

PATCHES = [
    (
        "from . import arabic_frontend as af\nfrom .numbers import expand_numbers\n",
        "from ..tiny_voca_ar import arabic_frontend as af  # rawi patch: reuse the vendored MSA rules\n"
        "from ..tiny_voca_ar.numbers import expand_numbers  # rawi patch: identical file\n",
    ),
    (
        "    import dizione\n    return dizione\n",
        "    from .. import dizione  # rawi patch: vendored package\n    return dizione\n",
    ),
    (
        "    missing = [p for p in dict.fromkeys(phrases) if p not in _cache]\n",
        "    if len(_cache) > 4096:  # rawi patch: bound the cache in a long-running server\n"
        "        _cache.clear()\n"
        "    missing = [p for p in dict.fromkeys(phrases) if p not in _cache]\n",
    ),
]


def _header(lines: list[str], body: str) -> str:
    return "".join(f"# {line}\n" for line in lines) + body


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--revision", help="model repo commit (default: current main)")
    args = parser.parse_args()
    revision = args.revision or HfApi().model_info(REPO).sha
    assert revision, "could not resolve the model revision"

    with tempfile.TemporaryDirectory() as tmp:
        src = Path(
            snapshot_download(
                REPO,
                revision=revision,
                allow_patterns=["code/*", "LICENSE", "onnx/model.json"],
                local_dir=tmp,
            )
        )
        dz, cs = VENDOR / "dizione", VENDOR / "tiny_voca_cs"
        shutil.rmtree(dz, ignore_errors=True)
        shutil.rmtree(cs, ignore_errors=True)
        (dz / "data").mkdir(parents=True)
        cs.mkdir(parents=True)

        dz_head = [
            f"Vendored from {SOURCE}",
            f"(commit {revision}), folder code/dizione/. Apache License 2.0.",
            "dizione by Muhammed Nazeem (github.com/n4ze3m/dizione). License: ./LICENSE",
        ]
        for f in sorted((src / "code" / "dizione").glob("*.py")):
            if f.name != "__main__.py":
                (dz / f.name).write_text(_header(dz_head, f.read_text("utf-8")), "utf-8")
        for f in sorted((src / "code" / "dizione" / "data").glob("*.txt")):
            shutil.copyfile(f, dz / "data" / f.name)
        shutil.copyfile(src / "code" / "dizione" / "LICENSE", dz / "LICENSE")

        text = (src / "code" / "tiny_voca" / "text.py").read_text("utf-8")
        for old, new in PATCHES:
            assert text.count(old) == 1, f"patch target not found: {old!r}"
            text = text.replace(old, new)
        cs_head = [
            f"Vendored from {SOURCE}",
            f"(commit {revision}), file code/tiny_voca/text.py. Apache License 2.0.",
            "Copyright the tiny-voca-arabic authors; based on tiny-voca by Muhammed Nazeem.",
            "Modified for Rawi: see src/rawi/vendor/README.md. License: ./LICENSE",
        ]
        (cs / "text.py").write_text(_header(cs_head, text), "utf-8")
        (cs / "__init__.py").write_text(
            _header(
                cs_head[:2],
                '"""tiny-voca-arabic-code-switching front end (rawi patch: package marker)."""\n',
            ),
            "utf-8",
        )
        shutil.copyfile(src / "LICENSE", cs / "LICENSE")
        expected = json.loads((src / "onnx" / "model.json").read_text("utf-8"))[
            "frontend_fingerprint"
        ]

    from rawi.vendor.tiny_voca_cs import text as vendored

    got = vendored.frontend_fingerprint()
    assert got == expected, f"front-end fingerprint {got} != model {expected}"
    print(f"revision {revision}")
    print(f"fingerprint {got} ({len(vendored.SYMBOLS)} symbols) matches onnx/model.json")


if __name__ == "__main__":
    main()
