from __future__ import annotations

import subprocess
import sys

from click.testing import Result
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


def test_bare_rawi_prints_banner_and_help() -> None:
    result = runner.invoke(app, [])
    assert result.exit_code == 0
    assert "|_| \\_\\" in result.output  # the R of the logo
    assert __version__ in result.output
    assert "pull" in result.output and "serve" in result.output


def test_help_shows_banner_with_commands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "|_| \\_\\" in result.output
    assert "pull" in result.output and "serve" in result.output


def test_subcommand_help_has_no_banner() -> None:
    result = runner.invoke(app, ["run", "--help"])
    assert result.exit_code == 0
    assert "|_| \\_\\" not in result.output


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


def _ask(input_text: str, **kwargs: bool) -> Result:
    import typer

    from rawi.ui import confirm

    probe = typer.Typer()

    @probe.command()
    def go() -> None:
        typer.echo(f"answer={confirm('Continue?', **kwargs)}")

    return runner.invoke(probe, [], input=input_text)


def test_confirm_shows_default_and_takes_it_on_enter() -> None:
    r = _ask("\n", default=True)
    assert "? Continue? [Y/n]" in r.output
    assert "answer=True" in r.output
    r = _ask("\n")
    assert "[y/N]" in r.output and "answer=False" in r.output


def test_confirm_reasks_on_unknown_answer() -> None:
    r = _ask("maybe\nyes\n")
    assert "Please answer y or n" in r.output and "answer=True" in r.output


def test_confirm_abort_on_no() -> None:
    r = _ask("n\n", abort=True)
    assert r.exit_code == 1 and "answer=" not in r.output
