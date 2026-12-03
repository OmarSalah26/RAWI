"""Rawi command line. Keep top-level imports light: ``rawi --help`` must stay fast.

Heavy libraries (torch, transformers, onnxruntime, faster_whisper) are imported only
inside the engine that needs them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import wraps
from typing import TYPE_CHECKING, Annotated, Any, TypeVar

import typer

from rawi import __version__
from rawi.errors import RawiError

if TYPE_CHECKING:
    from rich.console import Console

    from rawi.registry.manifest import Registry
    from rawi.registry.store import ProgressFn, Store

app = typer.Typer(
    name="rawi",
    help="Rawi (راوي): run Arabic speech models locally. TTS + STT with an OpenAI-compatible API.",
    no_args_is_help=True,
    add_completion=False,
)
models_app = typer.Typer(help="Browse the model library.", no_args_is_help=True)
app.add_typer(models_app, name="models")

F = TypeVar("F", bound=Callable[..., Any])


def _console(stderr: bool = False) -> Console:
    from rich.console import Console

    return Console(stderr=stderr)


def handle_errors(fn: F) -> F:
    """Print RawiError as a clean message with its fix command, exit code 1."""

    @wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except RawiError as exc:
            con = _console(stderr=True)
            con.print(f"[bold red]Error:[/] {exc.message}", highlight=False)
            if exc.fix:
                con.print(f"[bold]Fix:[/] {exc.fix}", highlight=False)
            raise typer.Exit(1) from None

    return wrapper  # type: ignore[return-value]


def _registry() -> Registry:
    from rawi.config import get_settings
    from rawi.registry.manifest import Registry

    return Registry.load(get_settings().home_dir / "models.local.yaml")


def _store() -> Store:
    from rawi.config import get_settings
    from rawi.registry.store import Store

    s = get_settings()
    return Store(s.models_dir, hf_token=s.hf_token)


@contextmanager
def _progress() -> Iterator[ProgressFn]:
    from rich.progress import (
        BarColumn,
        DownloadColumn,
        Progress,
        SpinnerColumn,
        TextColumn,
        TransferSpeedColumn,
    )

    with Progress(
        SpinnerColumn(),
        TextColumn("{task.description}"),
        BarColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
        console=_console(stderr=True),
        transient=False,
    ) as prog:
        tasks: dict[str, Any] = {}

        def update(label: str, done: int, total: int | None) -> None:
            if label not in tasks:
                tasks[label] = prog.add_task(label, total=total)
            prog.update(tasks[label], completed=done, total=total)

        yield update


def _fmt_mb(mb: float | None) -> str:
    if mb is None:
        return "?"
    return f"{mb / 1000:.1f} GB" if mb >= 1000 else f"{mb:.0f} MB"


@app.callback()
def main() -> None:
    """Rawi (راوي): run Arabic speech models locally."""


@app.command()
def version() -> None:
    """Print the Rawi version."""
    typer.echo(f"rawi {__version__}")


@app.command()
@handle_errors
def pull(model: Annotated[str, typer.Argument(help="Model name, or name:revision.")]) -> None:
    """Download a model into the local store."""
    spec = _registry().get(model)
    with _progress() as progress:
        local = _store().pull(spec, progress=progress)
    _console().print(
        f"[green]✓[/] Pulled [bold]{local.name}[/] ({_fmt_mb(local.size_mb)}) "
        f"at {local.resolved_revision[:12]}"
    )


@app.command("list")
@handle_errors
def list_models() -> None:
    """List downloaded models."""
    from rich.table import Table

    models = _store().list()
    if not models:
        _console().print("No models downloaded yet. Try: rawi pull tiny-voca-ar")
        return
    table = Table("NAME", "TASK", "SIZE", "REVISION", "PULLED AT")
    for m in models:
        table.add_row(
            m.name, m.spec.task, _fmt_mb(m.size_mb), m.resolved_revision[:12], m.pulled_at
        )
    _console().print(table)


@app.command()
@handle_errors
def rm(
    model: Annotated[str, typer.Argument(help="Model name.")],
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Do not ask for confirmation.")] = False,
) -> None:
    """Delete a downloaded model."""
    store = _store()
    local = store.require(model)
    if not yes:
        typer.confirm(f"Delete {local.name} ({_fmt_mb(local.size_mb)})?", abort=True)
    store.remove(model)
    _console().print(f"Deleted {model}")


@app.command()
@handle_errors
def show(model: Annotated[str, typer.Argument(help="Model name.")]) -> None:
    """Show a model's details and whether it is downloaded."""
    from rich.table import Table

    spec = _registry().get(model)
    local = _store().get(spec.name)
    table = Table(show_header=False, box=None)
    rows: list[tuple[str, str]] = [
        ("name", spec.name),
        ("task", spec.task),
        ("engine", spec.engine),
        ("repo", f"https://huggingface.co/{spec.repo}"),
        ("revision", spec.revision),
        ("languages", ", ".join(spec.languages) or "-"),
        ("dialects", ", ".join(spec.dialects) or "-"),
        ("voices", ", ".join(f"{v.id} ({v.name})" for v in spec.voices) or "-"),
        ("sample rate", str(spec.sample_rate or "-")),
        ("size", _fmt_mb(spec.size_mb)),
        ("license", spec.license or "-"),
        ("gated", "yes (needs HF_TOKEN + accepted terms)" if spec.gated else "no"),
        ("requires", f'pip install "rawi[{spec.requires_extra}]"' if spec.requires_extra else "-"),
        ("description", spec.description_en or "-"),
        ("الوصف", spec.description_ar or "-"),
        (
            "status",
            f"downloaded at {local.path} ({local.resolved_revision[:12]})"
            if local
            else f"not downloaded (rawi pull {spec.name})",
        ),
    ]
    from rich.markup import escape

    for k, v in rows:
        table.add_row(f"[bold]{k}[/]", escape(v))
    _console().print(table)


@models_app.command("available")
@handle_errors
def models_available() -> None:
    """List every model in the library, downloaded or not."""
    from rich.markup import escape
    from rich.table import Table

    reg = _registry()
    pulled = {m.name for m in _store().list()}
    table = Table(caption="* default for its task", caption_justify="left")
    for col in ("NAME", "TASK", "SIZE", "LICENSE", "GATED", "PULLED"):
        table.add_column(col, no_wrap=True)
    table.add_column("DESCRIPTION")
    for s in reg.all():
        star = "*" if s.name in (reg.default_tts, reg.default_stt) else ""
        table.add_row(
            s.name + star,
            s.task,
            _fmt_mb(s.size_mb),
            s.license or "-",
            "yes" if s.gated else "no",
            "✓" if s.name in pulled else "",
            escape(s.description_en or ""),
        )
    _console().print(table)
