"""Rawi command line. Keep top-level imports light: ``rawi --help`` must stay fast.

Heavy libraries (torch, transformers, onnxruntime, faster_whisper) are imported only
inside the engine that needs them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, TypeVar

import typer
from typer.core import TyperGroup

from rawi import __version__
from rawi.errors import RawiError
from rawi.ui import confirm

if TYPE_CHECKING:
    from rich.console import Console

    from rawi.registry.manifest import Registry
    from rawi.registry.store import ProgressFn, Store


class _BannerGroup(TyperGroup):
    """The top-level group: prints the RAWI banner above its help (bare ``rawi`` and ``--help``)."""

    # Any: Typer 0.29 ships its own click (typer._click), a private module.
    def format_help(self, ctx: Any, formatter: Any) -> None:
        from rawi.banner import print_banner

        print_banner()
        super().format_help(ctx, formatter)


app = typer.Typer(
    name="rawi",
    cls=_BannerGroup,
    help="Rawi (راوي): run Arabic speech models locally. TTS + STT with an OpenAI-compatible API.",
    add_completion=False,
)
models_app = typer.Typer(
    help="List every model you can download (rawi list shows the ones you have).",
    invoke_without_command=True,
)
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
            from rich.markup import escape

            con = _console(stderr=True)
            # escape(): otherwise Rich reads "[qwen]" in 'pip install "rawi-speech[qwen]"' as a tag.
            con.print(f"[bold red]Error:[/] {escape(exc.message)}", highlight=False)
            if exc.fix:
                con.print(f"[bold]Fix:[/] {escape(exc.fix)}", highlight=False)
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


def _ensure_extra(spec: Any, yes: bool) -> None:
    """Install a model's missing optional dependencies (with uv, else pip), asking first.

    Does nothing for models without ``requires_extra`` or when everything is installed.
    Answering no raises the usual MissingExtraError with the manual install command.
    """
    extra = spec.requires_extra
    if not extra:
        return
    import shlex

    from rich.markup import escape

    from rawi import extras
    from rawi.errors import MissingExtraError

    missing = extras.missing_requirements(extra)
    if not missing:
        return
    cmd = extras.install_command(extra, missing)
    con = _console(stderr=True)
    con.print(
        escape(f"{spec.name} needs the optional '{extra}' dependencies: {', '.join(missing)}"),
        highlight=False,
    )
    con.print(f"[dim]$ {escape(shlex.join(cmd))}[/]", highlight=False)
    con.print(
        "[dim]This installs into the environment Rawi runs in. Some extras pin different "
        "versions of torch or transformers (see the extras table in the README).[/]"
    )
    if not yes and not confirm("Install them now? This can take a few minutes."):
        raise MissingExtraError(spec.name, extra)
    extras.install(extra, missing)
    con.print(f"[green]✓[/] Installed the '{extra}' dependencies.")


@app.callback(invoke_without_command=True)
def main(ctx: typer.Context) -> None:
    """Rawi (راوي): run Arabic speech models locally."""
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())  # _BannerGroup adds the banner
        raise typer.Exit(0)


@app.command()
def version() -> None:
    """Print the Rawi version."""
    typer.echo(f"rawi {__version__}")


def _ensure_pulled(model: str, yes: bool) -> tuple[Any, Any]:
    """Resolve a model and make sure it is downloaded (asking first unless --yes)."""
    spec = _registry().get(model)
    store = _store()
    local = store.get(spec.name)
    if local is None:
        size = _fmt_mb(spec.size_mb)
        if not yes and not confirm(
            f"{spec.name} is not downloaded ({size}). Pull it now?", default=True
        ):
            from rawi.errors import ModelNotPulledError

            raise ModelNotPulledError(spec.name)
        _ensure_extra(spec, yes)
        with _progress() as progress:
            local = store.pull(spec, progress=progress)
    return spec, local


@app.command()
@handle_errors
def run(
    model: Annotated[str, typer.Argument(help="Model name, e.g. tiny-voca-ar.")],
    text: Annotated[
        str | None,
        typer.Argument(help="TTS: text to speak (or use -f). STT: path to an audio file."),
    ] = None,
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Where to write the WAV file.")
    ] = None,
    file: Annotated[
        Path | None, typer.Option("--file", "-f", help="Read the text from a UTF-8 file.")
    ] = None,
    voice: Annotated[str | None, typer.Option(help="Voice id or name.")] = None,
    speed: Annotated[float, typer.Option(help="1.0 = natural, higher = faster.")] = 1.0,
    pitch: Annotated[float, typer.Option(help="Pitch shift in semitones.")] = 0.0,
    play: Annotated[bool, typer.Option("--play", help="Play the audio when done.")] = False,
    language: Annotated[
        str, typer.Option(help="STT: language code, or 'auto' (Whisper only).")
    ] = "ar",
    fmt: Annotated[str, typer.Option("--format", help="STT output: text or json.")] = "text",
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="Pull and install missing dependencies without asking."),
    ] = False,
    local: Annotated[
        bool, typer.Option("--local", help="Run in this process even if a server is running.")
    ] = False,
) -> None:
    """Run a model once: speak text (TTS) or transcribe an audio file (STT).

    If `rawi serve` is running, the request goes to it (reusing the loaded model).
    """
    import time

    from rawi.config import get_settings
    from rawi.errors import InvalidInputError

    spec, local_model = _ensure_pulled(model, yes)
    if spec.task == "stt":
        source = text or (str(file) if file else None)
        if source is None:
            raise InvalidInputError("No audio file given.", fix=f"rawi run {spec.name} audio.wav")
        _transcribe(spec, local_model, Path(source), language, fmt, use_server=not local, yes=yes)
        return
    if file is not None:
        if text is not None:
            raise InvalidInputError("Give the text or --file, not both.", fix="rawi run --help")
        text = file.read_text(encoding="utf-8")
    if text is None:
        raise InvalidInputError("No text given.", fix=f'rawi run {spec.name} "مرحبا بكم"')

    settings = get_settings()
    con = _console(stderr=True)
    out = output or Path("speech.wav")
    client = None if local else _server_client()
    start = time.perf_counter()
    if client is not None:
        with client, con.status(f"Synthesizing on the server at {client.base_url}…"):
            data, warnings = client.speech(
                spec.name,
                text,
                voice=voice,
                speed=speed,
                pitch_shift=pitch,
                response_format="wav",
            )
        took = time.perf_counter() - start
        out.write_bytes(data)
        duration = _wav_duration(data)
    else:
        from rawi.audio.io import encode_wav
        from rawi.engines.base import TTSEngine
        from rawi.engines.factory import create_engine

        _ensure_extra(spec, yes)  # the model may have been pulled in another environment
        engine = create_engine(spec, local_model.path, settings.device, threads=settings.threads)
        assert isinstance(engine, TTSEngine)
        with con.status(f"Loading {spec.name}…"):
            engine.load()
        start = time.perf_counter()
        with con.status("Synthesizing…"):
            result = engine.synthesize(text, voice=voice, speed=speed, pitch_shift=pitch)
        took = time.perf_counter() - start
        warnings = result.warnings
        out.write_bytes(encode_wav(result.audio, result.sample_rate))
        duration = result.duration_s
    for w in warnings:
        con.print(f"[yellow]Warning:[/] {w}", highlight=False)
    rtf = duration / took if took > 0 else 0.0
    _console().print(
        f"[green]✓[/] Wrote {out} ({duration:.1f} s of audio in {took:.2f} s, "
        f"{rtf:.0f}x real time). The voice is synthetic."
    )
    if play:
        import shutil
        import subprocess
        import sys

        player = shutil.which("afplay") if sys.platform == "darwin" else None
        if player:
            subprocess.run([player, str(out)], check=False)
        else:
            con.print(f"No audio player found; open {out} to listen.")


def _server_client() -> Any:
    """A client for a running server on the configured host/port, or None."""
    from rawi.client import RawiClient
    from rawi.config import get_settings

    s = get_settings()
    client = RawiClient(s.host, s.port, s.api_key)
    if client.is_running():
        return client
    client.close()
    return None


def _wav_duration(data: bytes) -> float:
    import io
    import wave

    with wave.open(io.BytesIO(data)) as w:
        return float(w.getnframes()) / float(w.getframerate())


def _transcribe(
    spec: Any,
    local: Any,
    path: Path,
    language: str,
    fmt: str,
    use_server: bool = True,
    yes: bool = False,
) -> None:
    import json
    import time
    from dataclasses import asdict

    from rawi.audio.io import decode
    from rawi.config import get_settings
    from rawi.engines.base import STTEngine
    from rawi.engines.factory import create_engine
    from rawi.errors import InvalidInputError

    if fmt not in ("text", "json"):
        raise InvalidInputError(
            f"Unknown format '{fmt}'.", fix="Use --format text or --format json"
        )
    if not path.is_file():
        raise InvalidInputError(f"Audio file not found: {path}", fix="Check the path and retry")
    con = _console(stderr=True)
    client = _server_client() if use_server else None
    start = time.perf_counter()
    if client is not None:
        with client, con.status(f"Transcribing on the server at {client.base_url}…"):
            payload = client.transcribe(spec.name, path, language)
        took = time.perf_counter() - start
        text, duration = payload.get("text", ""), float(payload.get("duration", 0.0))
        as_json: dict[str, Any] = payload
    else:
        settings = get_settings()
        _ensure_extra(spec, yes)  # the model may have been pulled in another environment
        engine = create_engine(spec, local.path, settings.device, threads=settings.threads)
        assert isinstance(engine, STTEngine)
        audio, sr = decode(path.read_bytes(), 16000)
        with con.status(f"Loading {spec.name}…"):
            engine.load()
        start = time.perf_counter()
        with con.status("Transcribing…"):
            result = engine.transcribe(audio, sr, language=None if language == "auto" else language)
        took = time.perf_counter() - start
        text, duration, as_json = result.text, result.duration_s, asdict(result)
        if as_json.get("analysis") is None:
            as_json.pop("analysis", None)
    if fmt == "json":
        typer.echo(json.dumps(as_json, ensure_ascii=False, indent=2))
    else:
        typer.echo(text)
    con.print(f"[dim]{duration:.1f} s of audio in {took:.2f} s[/]")


@app.command()
@handle_errors
def pull(
    model: Annotated[str, typer.Argument(help="Model name, or name:revision.")],
    yes: Annotated[
        bool, typer.Option("--yes", "-y", help="Install missing dependencies without asking.")
    ] = False,
) -> None:
    """Download a model into the local store.

    Offers to install the model's missing optional dependencies first (with uv, else pip).
    """
    spec = _registry().get(model)
    _ensure_extra(spec, yes)
    with _progress() as progress:
        local = _store().pull(spec, progress=progress)
    _console().print(
        f"[green]✓[/] Pulled [bold]{local.name}[/] ({_fmt_mb(local.size_mb)}) "
        f"at {local.resolved_revision[:12]}"
    )


TaskOpt = Annotated[
    str | None,
    typer.Option("--task", "-t", help="Only tts (text to speech) or stt (speech to text)."),
]


def _check_task(task: str | None) -> None:
    from rawi.errors import InvalidInputError

    if task is not None and task not in ("tts", "stt"):
        raise InvalidInputError(f"Unknown task '{task}'.", fix="Use --task tts or --task stt")


@app.command("list")
@handle_errors
def list_models(task: TaskOpt = None) -> None:
    """List the models you have downloaded (rawi models shows every model)."""
    from rich.table import Table

    _check_task(task)
    models = [m for m in _store().list() if task is None or m.spec.task == task]
    con = _console()
    if not models:
        what = f"{task.upper()} models" if task else "models"
        con.print(f"No {what} downloaded yet.")
        con.print(_hint("See every model you can download", "rawi models"))
        con.print(_hint("Download one", "rawi pull tiny-voca-ar"))
        return
    table = Table("NAME", "TASK", "SIZE", "REVISION", "PULLED AT")
    for m in models:
        table.add_row(
            m.name, m.spec.task, _fmt_mb(m.size_mb), m.resolved_revision[:12], m.pulled_at
        )
    con.print(table)
    con.print(_hint("See every model you can download", "rawi models"))


def _hint(text: str, command: str) -> str:
    from rawi.ui import ACCENT

    return f"[dim]{text}:[/] [{ACCENT}]{command}[/]"


@app.command()
@handle_errors
def rm(
    model: Annotated[str, typer.Argument(help="Model name.")],
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Do not ask for confirmation.")] = False,
) -> None:
    """Delete a downloaded model."""
    store = _store()
    local = store.require(model)
    con = _console()
    if users := store.dependents(model):
        con.print(f"[yellow]Note:[/] {', '.join(users)} will stop working without {model}.")
    if not yes:
        confirm(f"Delete {local.name} ({_fmt_mb(local.size_mb)})?", abort=True)
    store.remove(model)
    con.print(f"Deleted {model}")
    base = store.get(local.spec.base_model) if local.spec.base_model else None
    if base is not None and not store.dependents(base.name):
        text = f"Its base model is still downloaded ({_fmt_mb(base.size_mb)}). Delete it too"
        con.print(_hint(text, f"rawi rm {base.name}"))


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
        (
            "requires",
            f'pip install "rawi-speech[{spec.requires_extra}]"' if spec.requires_extra else "-",
        ),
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


@models_app.callback()
@handle_errors
def models(ctx: typer.Context, task: TaskOpt = None) -> None:
    """List every model you can download, and which ones you already have."""
    if ctx.invoked_subcommand is None:
        _print_library(task)


@models_app.command("available")
@handle_errors
def models_available(task: TaskOpt = None) -> None:
    """Same as `rawi models` (kept for older scripts)."""
    _print_library(task)


def _print_library(task: str | None) -> None:
    from rich.markup import escape
    from rich.table import Table

    _check_task(task)
    reg = _registry()
    pulled = {m.name for m in _store().list()}
    specs = [s for s in reg.all() if task is None or s.task == task]
    table = Table(caption="* default for its task   ✓ downloaded", caption_justify="left")
    for col in ("NAME", "TASK", "SIZE", "LICENSE", "GATED", "PULLED"):
        table.add_column(col, no_wrap=True)
    table.add_column("DESCRIPTION")
    for s in specs:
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
    con = _console()
    con.print(table)
    con.print(_hint("Download one", "rawi pull <name>"))
    con.print(_hint("Details and voices", "rawi show <name>"))
    con.print(_hint("Only the ones you have", "rawi list"))


@app.command()
@handle_errors
def serve(
    host: Annotated[str | None, typer.Option(help="Bind address (RAWI_HOST).")] = None,
    port: Annotated[int | None, typer.Option(help="Port (RAWI_PORT).")] = None,
    keep_alive: Annotated[
        str | None, typer.Option(help="Default keep-alive, e.g. 5m, 0, -1 (RAWI_KEEP_ALIVE).")
    ] = None,
    device: Annotated[str | None, typer.Option(help="auto, cpu or mps (RAWI_DEVICE).")] = None,
) -> None:
    """Start the OpenAI-compatible API server."""
    import uvicorn

    from rawi.config import Settings
    from rawi.log import setup_logging
    from rawi.server.app import create_app

    overrides: dict[str, Any] = {
        k: v
        for k, v in {"host": host, "port": port, "keep_alive": keep_alive, "device": device}.items()
        if v is not None
    }
    settings = Settings(**overrides)
    setup_logging(settings.log_level)
    _console(stderr=True).print(
        f"Rawi {__version__} listening on http://{settings.host}:{settings.port} "
        f"(OpenAI base URL: http://{settings.host}:{settings.port}/v1)"
    )
    uvicorn.run(
        create_app(settings),
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.lower(),
        access_log=False,
    )


@app.command()
@handle_errors
def ps() -> None:
    """Show models loaded in the running server."""
    from rich.table import Table

    client = _server_client()
    if client is None:
        _console().print("Rawi server is not running. Start it with: rawi serve")
        raise typer.Exit(1)
    with client:
        models = client.ps()
    if not models:
        _console().print("No models loaded.")
        return
    table = Table("NAME", "TASK", "DEVICE", "MEMORY", "EXPIRES", "IN USE")
    for m in models:
        table.add_row(
            m["name"],
            m["task"],
            str(m["device"]),
            _fmt_mb(m["memory_mb"]),
            m["expires_at"] or "never",
            str(m["in_use"]),
        )
    _console().print(table)
