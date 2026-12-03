"""Ollama-style native API: /api/pull, /api/tags, /api/show, /api/delete, /api/ps."""

from __future__ import annotations

import json
import queue
from collections.abc import AsyncIterator
from typing import Annotated, Any

import anyio
from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse, StreamingResponse

from rawi.errors import RawiError
from rawi.server.schemas import NameRequest, PullRequest
from rawi.server.state import AppState, get_state

router = APIRouter(prefix="/api")

_DONE = object()


@router.post("/pull", response_model=None)
async def pull(
    body: PullRequest, state: Annotated[AppState, Depends(get_state)]
) -> StreamingResponse | JSONResponse:
    spec = state.manager.resolve(body.model or body.name)
    if not body.stream:
        local = await anyio.to_thread.run_sync(state.store.pull, spec)
        return JSONResponse({"status": "success", "name": local.name})

    events: queue.Queue[Any] = queue.Queue()

    def progress(label: str, done: int, total: int | None) -> None:
        events.put({"status": f"pulling {label}", "completed": done, "total": total})

    def work() -> None:
        try:
            local = state.store.pull(spec, progress=progress)
            events.put({"status": "success", "name": local.name})
        except RawiError as exc:
            events.put(exc.to_openai())
        except Exception as exc:  # report, don't kill the stream silently
            events.put(
                {"error": {"message": str(exc), "type": "server_error", "code": "download_failed"}}
            )
        finally:
            events.put(_DONE)

    async def gen() -> AsyncIterator[bytes]:
        yield json.dumps({"status": "pulling manifest", "name": spec.name}).encode() + b"\n"
        async with anyio.create_task_group() as tg:
            tg.start_soon(anyio.to_thread.run_sync, work)
            while True:
                try:
                    item = events.get_nowait()
                except queue.Empty:
                    await anyio.sleep(0.1)
                    continue
                if item is _DONE:
                    break
                yield json.dumps(item, ensure_ascii=False).encode() + b"\n"

    return StreamingResponse(gen(), media_type="application/x-ndjson")


@router.get("/tags")
async def tags(state: Annotated[AppState, Depends(get_state)]) -> dict[str, Any]:
    return {
        "models": [
            {
                "name": m.name,
                "model": m.name,
                "task": m.spec.task,
                "size": m.size_bytes,
                "digest": m.resolved_revision,
                "modified_at": m.pulled_at,
                "details": {"engine": m.spec.engine, "languages": m.spec.languages},
            }
            for m in state.store.list()
        ]
    }


@router.post("/show")
async def show(body: NameRequest, state: Annotated[AppState, Depends(get_state)]) -> dict[str, Any]:
    spec = state.manager.resolve(body.model or body.name)
    local = state.store.get(spec.name)
    return {
        "name": spec.name,
        "spec": spec.model_dump(mode="json"),
        "pulled": local is not None,
        "revision": local.resolved_revision if local else None,
        "size": local.size_bytes if local else None,
        "loaded": state.manager.is_loaded(spec.name),
    }


@router.delete("/delete")
async def delete(
    body: NameRequest, state: Annotated[AppState, Depends(get_state)]
) -> dict[str, str]:
    spec = state.manager.resolve(body.model or body.name)
    state.store.require(spec.name)
    await state.manager.unload(spec.name)
    await anyio.to_thread.run_sync(state.store.remove, spec.name)
    return {"status": "success"}


@router.get("/ps")
async def ps(state: Annotated[AppState, Depends(get_state)]) -> dict[str, Any]:
    return {"models": state.manager.ps()}
