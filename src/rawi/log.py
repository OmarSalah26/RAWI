"""Logging setup with a Rich handler. Use ``logging``, never ``print``, outside CLI output."""

from __future__ import annotations

import logging as _logging

_CONFIGURED = False


def setup_logging(level: str = "INFO") -> None:
    """Configure the ``rawi`` logger once. Rich is imported lazily to keep startup fast."""
    global _CONFIGURED
    logger = _logging.getLogger("rawi")
    logger.setLevel(level.upper())
    if _CONFIGURED:
        return
    from rich.logging import RichHandler

    handler = RichHandler(rich_tracebacks=True, show_path=False)
    handler.setFormatter(_logging.Formatter("%(message)s", datefmt="[%X]"))
    logger.addHandler(handler)
    logger.propagate = False
    _CONFIGURED = True
