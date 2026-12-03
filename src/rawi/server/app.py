"""FastAPI application factory."""

from __future__ import annotations

import logging
import secrets
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

import anyio
from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from rawi import __version__
from rawi.config import Settings, get_settings
from rawi.errors import RawiError
from rawi.manager import ModelManager
from rawi.registry.manifest import Registry
from rawi.registry.store import Store
from rawi.server.routes import health, native, openai_audio
from rawi.server.state import AppState

log = logging.getLogger("rawi.server")

PUBLIC_PATHS = {"/", "/health"}


def _error(status: int, message: str, type_: str, code: str) -> JSONResponse:
    return JSONResponse(
        {"error": {"message": message, "type": type_, "code": code}}, status_code=status
    )


def build_state(settings: Settings, manager: ModelManager | None = None) -> AppState:
    store = Store(settings.models_dir, hf_token=settings.hf_token)
    if manager is None:
        manager = ModelManager(
            Registry.load(settings.home_dir / "models.local.yaml"),
            store,
            device=settings.device,
            threads=settings.threads,
            default_keep_alive=settings.keep_alive,
            max_loaded=settings.max_loaded_models,
            num_parallel=settings.num_parallel,
        )
    return AppState(settings=settings, manager=manager, store=manager.store)


def create_app(
    settings: Settings | None = None,
    manager: ModelManager | None = None,
    reap_interval: float = 15.0,
) -> FastAPI:
    settings = settings or get_settings()
    state = build_state(settings, manager)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with anyio.create_task_group() as tg:
            tg.start_soon(state.manager.run_reaper, reap_interval)
            try:
                yield
            finally:
                tg.cancel_scope.cancel()
                with anyio.CancelScope(shield=True):
                    await state.manager.unload_all()

    app = FastAPI(title="Rawi", version=__version__, lifespan=lifespan)
    app.state.rawi = state

    @app.middleware("http")
    async def auth_and_log(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        started = time.perf_counter()
        key = settings.api_key
        if key and request.url.path not in PUBLIC_PATHS:
            given = request.headers.get("authorization", "")
            token = given[7:] if given.lower().startswith("bearer ") else ""
            if not secrets.compare_digest(token.encode(), key.encode()):
                return _error(
                    401,
                    "Missing or invalid API key. Send 'Authorization: Bearer <RAWI_API_KEY>'.",
                    "authentication_error",
                    "invalid_api_key",
                )
        response = await call_next(request)
        # Health probes (Docker HEALTHCHECK, load balancers) would flood the log at INFO.
        level = logging.DEBUG if request.url.path in PUBLIC_PATHS else logging.INFO
        log.log(
            level,
            "%s %s -> %d (%.0f ms)",
            request.method,
            request.url.path,
            response.status_code,
            (time.perf_counter() - started) * 1000,
        )
        return response

    @app.exception_handler(RawiError)
    async def rawi_error(_request: Request, exc: RawiError) -> JSONResponse:
        return JSONResponse(exc.to_openai(), status_code=exc.http_status)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        where = ".".join(str(p) for p in first.get("loc", ()) if p != "body")
        msg = f"Invalid request: {where or 'body'}: {first.get('msg', 'invalid value')}"
        return _error(400, msg, "invalid_request_error", "invalid_request")

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = "not_found" if exc.status_code == 404 else "http_error"
        return _error(exc.status_code, str(exc.detail), "invalid_request_error", code)

    @app.exception_handler(Exception)
    async def unexpected(_request: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled error")
        return _error(500, f"Internal error: {exc}", "server_error", "internal_error")

    app.include_router(health.router)
    app.include_router(openai_audio.router)
    app.include_router(native.router)
    return app
