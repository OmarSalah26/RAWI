"""Shared CLI look: the palette and a styled yes/no prompt.

Rich is imported inside the functions so importing this module stays cheap.
"""

from __future__ import annotations

# Palette (from the reference design the banner follows).
RULE = "#1339A2"  # dashed rules
ART = "#8B9CC8"  # logo and prompt labels
ACCENT = "#82C287"  # commands and default answers

_YES = {"y", "yes"}
_NO = {"n", "no"}


def confirm(question: str, *, default: bool = False, abort: bool = False) -> bool:
    """Ask a yes/no question on stderr, in the banner's style.

    Looks like ``? Pull tiny-voca-ar now? [Y/n]`` with the label in blue and the
    default answer in green. Enter takes the default; anything other than y/yes/n/no
    asks again. With ``abort=True`` a "no" raises ``typer.Abort`` (like ``typer.confirm``).
    End of input (Ctrl-D, closed stdin) also aborts.
    """
    import typer
    from rich.console import Console
    from rich.markup import escape

    con = Console(stderr=True, highlight=False)
    choices = f"[bold {ACCENT}]Y[/]/n" if default else f"y/[bold {ACCENT}]N[/]"
    prompt = f"[bold {ACCENT}]?[/] [bold {ART}]{escape(question)}[/] \\[{choices}] "
    while True:
        try:
            answer = con.input(prompt).strip().lower()
        except EOFError:
            con.print()
            raise typer.Abort() from None
        if not answer:
            result = default
        elif answer in _YES:
            result = True
        elif answer in _NO:
            result = False
        else:
            con.print(f"[dim]Please answer [{ACCENT}]y[/] or [{ACCENT}]n[/].[/]")
            continue
        if abort and not result:
            raise typer.Abort()
        return result
