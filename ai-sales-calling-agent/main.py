"""AI Sales Calling Agent - application entry point.

Run the API server with:
    python main.py
or:
    uvicorn app.api:app --reload
"""

from __future__ import annotations

import logging

from app.api import app

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    """Start the FastAPI application with uvicorn."""
    import uvicorn

    logger.info("Starting AI Sales Calling Agent API...")
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)


if __name__ == "__main__":
    main()
