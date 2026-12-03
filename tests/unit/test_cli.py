from __future__ import annotations

import subprocess
import sys

from typer.testing import CliRunner

from rawi import __version__
from rawi.cli import app

runner = CliRunner()

HEAVY = ("torch", "transformers", "onnxruntime", "faster_whisper", "ctranslate2")


def test_version_prints_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.output.strip() == f"rawi {__version__}"


def test_help_lists_version_command() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "version" in result.output


def test_help_imports_no_heavy_libraries() -> None:
    code = (
        "import sys\n"
        "from typer.testing import CliRunner\n"
        "from rawi.cli import app\n"
        "CliRunner().invoke(app, ['--help'])\n"
        f"bad = [m for m in {HEAVY!r} if m in sys.modules]\n"
        "print(','.join(bad))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == ""


def test_python_m_rawi() -> None:
    out = subprocess.run(
        [sys.executable, "-m", "rawi", "version"], capture_output=True, text=True, check=True
    )
    assert __version__ in out.stdout
