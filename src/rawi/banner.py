"""The RAWI banner shown above the top-level help (``rawi`` and ``rawi --help``).

A static string (no figlet dependency) so ``rawi --help`` stays fast. Rich is imported
only inside :func:`print_banner`.
"""

from __future__ import annotations

from rawi import __version__
from rawi.ui import ACCENT, ART, RULE

# Figlet "standard" style, drawn by hand.
LOGO = r"""
   ____       _     __        __  ___
  |  _ \     / \    \ \      / / |_ _|
  | |_) |   / _ \    \ \ /\ / /   | |
  |  _ <   / ___ \    \ V  V /    | |
  |_| \_\ /_/   \_\    \_/\_/    |___|
""".strip("\n")

RULE_WIDTH = 64


def print_banner() -> None:
    """Print the logo between dashed rules, then a one-paragraph intro."""
    from rich.console import Console

    con = Console(highlight=False)
    rule = f"[{RULE}]{'-' * RULE_WIDTH}[/]"
    con.print()
    con.print(rule)
    con.print()
    con.print(f"[bold {ART}]{LOGO}[/]")
    con.print()
    con.print(f"  [{ART}]راوي[/]  ·  local Arabic speech  ·  [{ACCENT}]v{__version__}[/]")
    con.print()
    con.print(rule)
    con.print()
    con.print(
        "Run Arabic text-to-speech and speech-to-text models on this machine, from the\n"
        "terminal or through an OpenAI-compatible API. No audio leaves your computer."
    )
    con.print()
    con.print(
        f"Get started: [{ACCENT}]rawi pull tiny-voca-ar[/], then "
        f'[{ACCENT}]rawi run tiny-voca-ar "مرحبا بكم"[/].\n'
        f"Models: [{ACCENT}]rawi models[/] (all you can download) · "
        f"[{ACCENT}]rawi list[/] (the ones you have).\n"
        "All commands are listed below. Add --help after one to see its options."
    )
    con.print()
