"""Rawi command line. Keep top-level imports light: ``rawi --help`` must stay fast.

Heavy libraries (torch, transformers, onnxruntime, faster_whisper) are imported only
inside the engine that needs them.
"""

from __future__ import annotations

import typer

from rawi import __version__

app = typer.Typer(
    name="rawi",
    help="Rawi (راوي): run Arabic speech models locally. TTS + STT with an OpenAI-compatible API.",
    no_args_is_help=True,
    add_completion=False,
)


@app.callback()
def main() -> None:
    """Rawi (راوي): run Arabic speech models locally."""


@app.command()
def version() -> None:
    """Print the Rawi version."""
    typer.echo(f"rawi {__version__}")
