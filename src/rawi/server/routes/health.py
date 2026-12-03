from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import PlainTextResponse

from rawi import __version__

router = APIRouter()


@router.get("/", response_class=PlainTextResponse, include_in_schema=False)
async def root() -> str:
    return "Rawi is running"


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}
