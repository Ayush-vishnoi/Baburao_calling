"""LLM provider abstraction using LangChain over the OpenAI-compatible gateway.

Credentials are read from environment variables (LLM_API_KEY, LLM_BASE_URL,
LLM_MODEL) - nothing is hardcoded. Call read_config() first if the caller is
responsible for loading .env; otherwise call load_config() which loads .env
from the project root before reading the variables. This module only wires up
ChatOpenAI; it does not implement conversation state, tools, RAG, STT, TTS,
DB or telephony.
"""

from __future__ import annotations

import math
import os
from collections.abc import AsyncIterator, Sequence
from contextlib import aclosing
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from langchain_core.messages import AIMessageChunk, BaseMessage
from langchain_openai import ChatOpenAI

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None  # type: ignore[assignment]


class LLMConfigError(ValueError):
    """Raised when required LLM configuration is missing or invalid."""


_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


@dataclass(frozen=True)
class LLMSettings:
    api_key: str = field(repr=False)
    base_url: str = field(repr=False)
    model: str
    temperature: float
    timeout: float
    max_retries: int


def _number(name, default, parse, valid):
    try:
        value = parse(os.getenv(name, default))
        if valid(value):
            return value
    except ValueError:
        pass
    raise LLMConfigError(f"Invalid value for {name}.")


def read_config() -> LLMSettings:
    """Validate a fresh environment snapshot without echoing sensitive values."""
    names = ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL")
    values = [os.getenv(name, "").strip() for name in names]
    missing = [name for name, value in zip(names, values) if not value]
    if missing:
        raise LLMConfigError(f"Missing LLM configuration: {', '.join(missing)}.")
    key, url, model = values
    try:
        parsed = urlsplit(url)
        valid_url = (
            parsed.scheme in {"http", "https"} and parsed.hostname
            and parsed.username is None and parsed.password is None
            and not parsed.query and not parsed.fragment
            and not parsed.path.rstrip("/").endswith("/chat/completions")
        )
        _ = parsed.port
    except ValueError:
        valid_url = False
    if not valid_url:
        raise LLMConfigError("LLM_BASE_URL must be an HTTP(S) API base URL without embedded credentials.")
    return LLMSettings(
        key, url, model,
        _number("LLM_TEMPERATURE", "0.7", float, lambda v: 0 <= v <= 2),
        _number("LLM_TIMEOUT_SECONDS", "30", float, lambda v: math.isfinite(v) and v > 0),
        _number("LLM_MAX_RETRIES", "2", int, lambda v: v >= 0),
    )


def load_config() -> None:
    """Load optional local defaults without overriding the process environment."""
    if load_dotenv is not None:
        load_dotenv(_ENV_FILE, override=False)


def ensure_config() -> None:
    """Validate the active settings without making a provider request."""
    read_config()


def create_chat_model(temperature: float | None = None) -> ChatOpenAI:
    """Create the ChatOpenAI client configured for the gateway.

    Args:
        temperature: Overrides the configured default response randomness.

    Returns:
        A configured langchain_openai.ChatOpenAI instance.

    Raises:
        LLMConfigError: If required environment variables are missing.
    """
    settings = read_config()
    return ChatOpenAI(
        api_key=settings.api_key,
        base_url=settings.base_url,
        model=settings.model,
        temperature=settings.temperature if temperature is None else temperature,
        timeout=settings.timeout,
        max_retries=settings.max_retries,
    )


def chat(messages: Sequence[BaseMessage], temperature: float | None = None):
    """Send messages to the model and return the raw completion.

    Args:
        messages: Sequence of LangChain message objects (e.g.
            langchain_core.messages.HumanMessage / SystemMessage).
        temperature: Controls response randomness (0.0-1.0).

    Returns:
        The model's response as a string.
    """
    return create_chat_model(temperature=temperature).invoke(list(messages)).content


async def achat(messages: Sequence[BaseMessage], temperature: float | None = None):
    """Return raw completion content using LangChain's async transport."""
    model = create_chat_model(temperature=temperature)
    return (await model.ainvoke(list(messages))).content


async def astream_chat(
    messages: Sequence[BaseMessage], temperature: float | None = None,
) -> AsyncIterator[AIMessageChunk]:
    """Yield raw model deltas internally, never directly to TTS."""
    model = create_chat_model(temperature=temperature)
    async with aclosing(model.astream(list(messages))) as stream:
        async for chunk in stream:
            yield chunk
