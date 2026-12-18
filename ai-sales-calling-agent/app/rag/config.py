"""RAG settings. Unconfigured RAG does not change the voice or CLI paths."""

import os
from dataclasses import dataclass, field
from urllib.parse import urlsplit

DIMENSIONS = 1024


@dataclass(frozen=True)
class Settings:
    dsn: str = field(repr=False)
    provider: str = "local"
    model: str = "BAAI/bge-m3"
    revision: str = "5617a9f61b028005a4858fdac845db406aefb181"
    endpoint: str = field(default="", repr=False)
    api_key: str = field(default="", repr=False)
    top_k: int = 3
    threshold: float = 0.55
    timeout: float = 1.5

    @property
    def index_model(self) -> str:
        return f"{self.provider}:{self.model}@{self.revision}"


def settings() -> Settings | None:
    if os.getenv("RAG_ENABLED", "false").lower() != "true":
        return None
    dsn = os.getenv("RAG_DATABASE_URL", "").strip()
    if not dsn:
        raise ValueError("RAG_DATABASE_URL is required when RAG_ENABLED=true.")
    provider = os.getenv("RAG_EMBEDDING_PROVIDER", "local")
    endpoint = os.getenv("RAG_EMBEDDING_BASE_URL", "").rstrip("/")
    if provider not in {"local", "openai"}:
        raise ValueError("RAG_EMBEDDING_PROVIDER must be local or openai.")
    if provider == "openai":
        parsed = urlsplit(endpoint)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("RAG_EMBEDDING_BASE_URL must be an HTTPS API base.")
        if not os.getenv("RAG_EMBEDDING_API_KEY") or not os.getenv("RAG_EMBEDDING_REVISION"):
            raise ValueError("Remote embeddings require RAG_EMBEDDING_API_KEY and RAG_EMBEDDING_REVISION.")
    cfg = Settings(
        dsn, provider, os.getenv("RAG_EMBEDDING_MODEL", Settings.model),
        os.getenv("RAG_EMBEDDING_REVISION", Settings.revision),
        endpoint, os.getenv("RAG_EMBEDDING_API_KEY", ""),
        int(os.getenv("RAG_TOP_K", "3")), float(os.getenv("RAG_MIN_SIMILARITY", "0.55")),
        float(os.getenv("RAG_TIMEOUT_SECONDS", "1.5")),
    )
    if not (1 <= cfg.top_k <= 8 and 0 <= cfg.threshold <= 1 and 0.1 <= cfg.timeout <= 5):
        raise ValueError("RAG top-k, threshold or timeout is out of range.")
    return cfg
