"""Unit tests for the FastAPI application layer.

Uses the in-process TestClient - no server or network required.

Run: cd ai-sales-calling-agent && pytest -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# Make the project root importable regardless of the caller's cwd.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import __version__  # noqa: E402
from app.api import app  # noqa: E402


@pytest.fixture()
def client():
    """In-process FastAPI test client."""
    with TestClient(app) as test_client:
        yield test_client


class TestHealth:
    def test_health_returns_ok(self, client):
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_payload(self, client):
        payload = client.get("/health").json()
        assert payload["status"] == "ok"
        assert payload["version"] == __version__

    def test_openapi_schema_is_served(self, client):
        response = client.get("/openapi.json")
        assert response.status_code == 200
        assert response.json()["info"]["title"] == "AI Sales Calling Agent"

    def test_unknown_route_returns_404(self, client):
        assert client.get("/does-not-exist").status_code == 404
