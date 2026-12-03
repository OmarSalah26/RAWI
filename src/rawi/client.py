"""Thin HTTP client for a running ``rawi serve`` (used by the CLI)."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from urllib.parse import unquote

import httpx

from rawi.errors import RawiError


class ServerError(RawiError):
    """An error returned by the Rawi server, passed through to the CLI."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


class RawiClient:
    def __init__(self, host: str, port: int, api_key: str | None = None, timeout: float = 600):
        connect_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
        self.base_url = f"http://{connect_host}:{port}"
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._http = httpx.Client(base_url=self.base_url, headers=headers, timeout=timeout)

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> RawiClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def is_running(self) -> bool:
        try:
            r = self._http.get("/health", timeout=0.5)
            return r.status_code == 200 and r.json().get("status") == "ok"
        except (httpx.HTTPError, ValueError):
            return False

    def _check(self, r: httpx.Response) -> httpx.Response:
        if r.status_code >= 400:
            try:
                message = r.json()["error"]["message"]
            except (ValueError, KeyError, TypeError):
                message = r.text or f"HTTP {r.status_code}"
            raise ServerError(r.status_code, message)
        return r

    def speech(self, model: str, text: str, **params: Any) -> tuple[bytes, list[str]]:
        r = self._check(
            self._http.post("/v1/audio/speech", json={"model": model, "input": text, **params})
        )
        raw = r.headers.get("x-rawi-warnings")
        return r.content, ([unquote(raw)] if raw else [])

    def transcribe(self, model: str, path: Path, language: str | None) -> dict[str, Any]:
        data = {"model": model, "response_format": "verbose_json", "language": language or "auto"}
        with path.open("rb") as f:
            r = self._check(
                self._http.post(
                    "/v1/audio/transcriptions", data=data, files={"file": (path.name, f)}
                )
            )
        result: dict[str, Any] = r.json()
        return result

    def ps(self) -> list[dict[str, Any]]:
        models: list[dict[str, Any]] = self._check(self._http.get("/api/ps")).json()["models"]
        return models
