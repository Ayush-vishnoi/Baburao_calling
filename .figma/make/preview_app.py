"""Expose the existing FastAPI docs at the Make preview root."""

from main import app as api


async def app(scope, receive, send):
    if scope["type"] == "http" and scope["path"] == "/" and api.docs_url:
        scope = {**scope, "path": api.docs_url, "raw_path": api.docs_url.encode()}
    await api(scope, receive, send)
