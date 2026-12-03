"""Model manager: lazy loading, keep_alive, LRU eviction, per-model locks (Ollama-style).

    async with manager.use("tiny-voca-ar", keep_alive="5m") as engine:
        result = await anyio.to_thread.run_sync(engine.synthesize, text)

``keep_alive``: a duration (``"30s"``, ``"5m"``, ``"1h"``, seconds as a number), ``"0"`` to
unload right after the request, or ``"-1"`` to keep the model loaded forever.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import anyio

from rawi.engines.base import Engine
from rawi.errors import InvalidInputError
from rawi.registry.manifest import ModelSpec, Registry
from rawi.registry.store import Store

log = logging.getLogger("rawi.manager")

REAP_INTERVAL_S = 15.0
_DURATION = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*(ms|s|m|h)?\s*$")
_UNITS = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0, None: 1.0}

EngineFactory = Callable[..., Engine]


def parse_keep_alive(value: str | float | None) -> float | None:
    """Seconds to keep a model loaded after a request. ``None`` means forever."""
    if value is None:
        return 300.0
    if isinstance(value, (int, float)):
        seconds = float(value)
    else:
        m = _DURATION.match(value)
        if not m:
            raise InvalidInputError(
                f"Invalid keep_alive '{value}'.",
                fix='Use a duration such as "30s", "5m", "1h", "0" (unload now) or "-1" (forever)',
            )
        seconds = float(m.group(1)) * _UNITS[m.group(2)]
    return None if seconds < 0 else seconds


@dataclass
class Loaded:
    name: str
    engine: Engine
    limiter: anyio.Semaphore
    expires_at: float | None = None  # monotonic time; None = never
    last_used: float = 0.0
    in_use: int = 0
    loaded_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class ModelManager:
    def __init__(
        self,
        registry: Registry,
        store: Store,
        engine_factory: EngineFactory | None = None,
        *,
        device: str = "auto",
        threads: int = 0,
        default_keep_alive: str = "5m",
        max_loaded: int = 3,
        num_parallel: int = 1,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if engine_factory is None:
            from rawi.engines.factory import create_engine

            engine_factory = create_engine
        self.registry = registry
        self.store = store
        self.engine_factory = engine_factory
        self.device = device
        self.threads = threads
        self.default_keep_alive = default_keep_alive
        self.max_loaded = max_loaded
        self.num_parallel = num_parallel
        self.clock = clock
        self._loaded: dict[str, Loaded] = {}
        self._locks: dict[str, anyio.Lock] = {}

    # ---- lookups ---------------------------------------------------------------------------

    def resolve(self, ref: str) -> ModelSpec:
        return self.registry.get(ref)

    def is_loaded(self, name: str) -> bool:
        return name in self._loaded

    # ---- use -------------------------------------------------------------------------------

    @asynccontextmanager
    async def use(self, ref: str, keep_alive: str | float | None = None) -> AsyncIterator[Engine]:
        """Load (if needed) and hold a model for one request."""
        spec = self.resolve(ref)
        ttl = parse_keep_alive(keep_alive if keep_alive is not None else self.default_keep_alive)
        entry = await self._ensure_loaded(spec)
        entry.in_use += 1
        try:
            async with entry.limiter:
                entry.last_used = self.clock()
                yield entry.engine
        finally:
            entry.in_use -= 1
            entry.last_used = self.clock()
            entry.expires_at = None if ttl is None else entry.last_used + ttl
            if ttl == 0 and entry.in_use == 0:
                await self.unload(spec.name)

    async def _ensure_loaded(self, spec: ModelSpec) -> Loaded:
        lock = self._locks.setdefault(spec.name, anyio.Lock())
        async with lock:
            entry = self._loaded.get(spec.name)
            if entry is not None:
                return entry
            local = self.store.require(spec.name)
            await self._make_room()
            engine = self.engine_factory(
                local.spec, Path(local.path), self.device, threads=self.threads
            )
            started = time.perf_counter()
            await anyio.to_thread.run_sync(engine.load)
            log.info("loaded %s in %.2fs", spec.name, time.perf_counter() - started)
            entry = Loaded(
                spec.name,
                engine,
                anyio.Semaphore(max(1, self.num_parallel)),
                last_used=self.clock(),
            )
            self._loaded[spec.name] = entry
            return entry

    async def _make_room(self) -> None:
        while len(self._loaded) >= self.max_loaded:
            idle = [e for e in self._loaded.values() if e.in_use == 0]
            if not idle:
                log.warning("all %d loaded models are busy; loading one more", len(self._loaded))
                return
            victim = min(idle, key=lambda e: e.last_used)
            log.info("evicting %s (least recently used)", victim.name)
            await self.unload(victim.name)

    # ---- unloading -------------------------------------------------------------------------

    async def unload(self, name: str) -> bool:
        entry = self._loaded.pop(name, None)
        if entry is None:
            return False
        await anyio.to_thread.run_sync(entry.engine.unload)
        log.info("unloaded %s", name)
        return True

    async def reap(self) -> list[str]:
        """Unload models whose keep_alive expired. Returns their names."""
        now = self.clock()
        expired = [
            e.name
            for e in self._loaded.values()
            if e.in_use == 0 and e.expires_at is not None and e.expires_at <= now
        ]
        for name in expired:
            await self.unload(name)
        return expired

    async def unload_all(self) -> None:
        for name in list(self._loaded):
            await self.unload(name)

    async def run_reaper(self, interval: float = REAP_INTERVAL_S) -> None:
        while True:
            await anyio.sleep(interval)
            with suppress(Exception):
                await self.reap()

    # ---- status ----------------------------------------------------------------------------

    def ps(self) -> list[dict[str, Any]]:
        now_mono = self.clock()
        now = datetime.now(timezone.utc)
        out = []
        for e in self._loaded.values():
            expires = (
                None
                if e.expires_at is None
                else (now + timedelta(seconds=max(0.0, e.expires_at - now_mono))).isoformat(
                    timespec="seconds"
                )
            )
            out.append(
                {
                    "name": e.name,
                    "task": e.engine.spec.task,
                    "engine": e.engine.spec.engine,
                    "device": getattr(e.engine, "active_device", e.engine.device),
                    "memory_mb": e.engine.memory_estimate_mb,
                    "loaded_at": e.loaded_at.isoformat(timespec="seconds"),
                    "expires_at": expires,
                    "in_use": e.in_use,
                }
            )
        return out
