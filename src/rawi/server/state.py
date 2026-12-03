"""Objects shared by the routes, stored on ``app.state``."""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import Request

from rawi.config import Settings
from rawi.manager import ModelManager
from rawi.registry.store import Store


@dataclass
class AppState:
    settings: Settings
    manager: ModelManager
    store: Store


def get_state(request: Request) -> AppState:
    state: AppState = request.app.state.rawi
    return state
