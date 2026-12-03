from __future__ import annotations

import anyio
import pytest

from rawi.errors import InvalidInputError, ModelNotFoundError, ModelNotPulledError
from rawi.manager import ModelManager, parse_keep_alive

from .conftest import Clock, FakeSTT, FakeTTS, SlowEngine

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.parametrize(
    ("value", "seconds"),
    [
        (None, 300.0),
        ("5m", 300.0),
        ("30s", 30.0),
        ("1h", 3600.0),
        ("0", 0.0),
        (10, 10.0),
        ("-1", None),
        (-1, None),
        ("250ms", 0.25),
    ],
)
def test_parse_keep_alive(value: object, seconds: float | None) -> None:
    assert parse_keep_alive(value) == seconds  # type: ignore[arg-type]


def test_parse_keep_alive_rejects_garbage() -> None:
    with pytest.raises(InvalidInputError, match="keep_alive"):
        parse_keep_alive("soon")


async def test_loads_once_and_reuses(manager: ModelManager) -> None:
    for _ in range(3):
        async with manager.use("tiny-voca-ar") as engine:
            assert engine.loaded
    assert FakeTTS.loads == 1
    assert manager.is_loaded("tiny-voca-ar")


async def test_keep_alive_zero_unloads_immediately(manager: ModelManager) -> None:
    async with manager.use("tiny-voca-ar", keep_alive="0"):
        pass
    assert not manager.is_loaded("tiny-voca-ar")
    assert FakeTTS.unloads == 1


async def test_reaper_unloads_after_expiry(manager: ModelManager, clock: Clock) -> None:
    async with manager.use("tiny-voca-ar", keep_alive="10s"):
        pass
    clock.t += 9
    assert await manager.reap() == []
    clock.t += 2
    assert await manager.reap() == ["tiny-voca-ar"]
    assert FakeTTS.unloads == 1


async def test_negative_keep_alive_never_expires(manager: ModelManager, clock: Clock) -> None:
    async with manager.use("tiny-voca-ar", keep_alive="-1"):
        pass
    clock.t += 10**9
    assert await manager.reap() == []
    assert manager.ps()[0]["expires_at"] is None


async def test_busy_models_are_not_reaped(manager: ModelManager, clock: Clock) -> None:
    entered, release = anyio.Event(), anyio.Event()

    async def hold() -> None:
        async with manager.use("tiny-voca-ar", keep_alive="1s"):
            entered.set()
            await release.wait()

    async with anyio.create_task_group() as tg:
        tg.start_soon(hold)
        await entered.wait()
        async with manager.use("whisper-turbo", keep_alive="1s"):
            pass
        clock.t += 5
        assert await manager.reap() == ["whisper-turbo"]  # tiny-voca-ar is busy
        release.set()
    clock.t += 5
    assert await manager.reap() == ["tiny-voca-ar"]


async def test_release_from_another_task(manager: ModelManager) -> None:
    """Streaming responses enter use() in the request task and exit in the body task."""
    ctx = manager.use("tiny-voca-ar")
    await ctx.__aenter__()

    async def finish() -> None:
        await ctx.__aexit__(None, None, None)

    async with anyio.create_task_group() as tg:
        tg.start_soon(finish)
    assert manager.ps()[0]["in_use"] == 0
    with anyio.fail_after(1):  # the slot was released
        async with manager.use("tiny-voca-ar"):
            pass


async def test_lru_eviction(manager: ModelManager, clock: Clock) -> None:
    # max_loaded=2
    async with manager.use("tiny-voca-ar"):
        pass
    clock.t += 1
    async with manager.use("whisper-turbo"):
        pass
    clock.t += 1
    async with manager.use("tiny-voca-ar"):  # touch: whisper-turbo is now LRU
        pass
    clock.t += 1
    async with manager.use("whisper-small"):
        pass
    assert manager.is_loaded("tiny-voca-ar")
    assert manager.is_loaded("whisper-small")
    assert not manager.is_loaded("whisper-turbo")
    assert FakeSTT.unloads == 1


async def test_concurrent_first_requests_load_once(manager: ModelManager) -> None:
    manager.engine_factory = lambda spec, path, device, **kw: SlowEngine(spec, path, device)
    SlowEngine.gate.clear()
    SlowEngine.loads = 0
    seen = []

    async def worker() -> None:
        async with manager.use("tiny-voca-ar") as engine:
            seen.append(engine)

    async with anyio.create_task_group() as tg:
        for _ in range(4):
            tg.start_soon(worker)
        await anyio.sleep(0.05)
        SlowEngine.gate.set()
    assert SlowEngine.loads == 1
    assert len({id(e) for e in seen}) == 1


async def test_unknown_and_unpulled(manager: ModelManager) -> None:
    with pytest.raises(ModelNotFoundError):
        async with manager.use("tiny-voka-ar"):
            pass
    with pytest.raises(ModelNotPulledError):
        async with manager.use("cohere-ar"):
            pass


async def test_ps_and_unload_all(manager: ModelManager) -> None:
    async with manager.use("tiny-voca-ar"):
        busy = manager.ps()
    assert busy[0]["in_use"] == 1 and busy[0]["task"] == "tts"
    assert manager.ps()[0]["in_use"] == 0
    await manager.unload_all()
    assert manager.ps() == []
