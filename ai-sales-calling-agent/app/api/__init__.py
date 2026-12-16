"""HTTP API layer for the AI Sales Calling Agent."""

from __future__ import annotations

from fastapi import FastAPI

from app import __version__

app = FastAPI(
    title="AI Sales Calling Agent",
    description="Voice-driven AI agent that qualifies leads and books meetings.",
    version=__version__,
)


@app.get("/health", tags=["system"])
async def health() -> dict[str, str]:
    """Liveness probe."""
    return {"status": "ok", "version": __version__}
