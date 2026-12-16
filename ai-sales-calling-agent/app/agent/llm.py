"""LLM provider abstraction using LangChain over the OpenAI-compatible gateway.

Credentials are read from environment variables (LLM_API_KEY, LLM_BASE_URL,
LLM_MODEL) - nothing is hardcoded. Call read_config() first if the caller is
responsible for loading .env; otherwise call load_config() which loads .env
from the project root before reading the variables. This module only wires up
ChatOpenAI; it does not implement conversation state, tools, RAG, STT, TTS,
DB or telephony.
"""

from __future__ import annotations

import os

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None  # type: ignore[assignment]


class LLMConfigError(ValueError):
    """Raised when required LLM configuration is missing or invalid."""


# --- Configuration ---
_API_KEY: str | None = None
_BASE_URL: str | None = None
_MODEL: str | None = None

# Locate the project root: walk up from this module looking for .gitignore
# (which is a root-level file), then the sibling .env.
_PROJECT_ROOT: str | None = None
for _dir in (
    os.path.dirname(os.path.abspath(__file__)),
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
):
    if os.path.isfile(os.path.join(_dir, ".gitignore")):
        _PROJECT_ROOT = _dir
        break


def read_config() -> None:
    """Read LLM configuration from environment variables only."""
    global _API_KEY, _BASE_URL, _MODEL
    _API_KEY = os.getenv("LLM_API_KEY")
    _BASE_URL = os.getenv("LLM_BASE_URL")
    _MODEL = os.getenv("LLM_MODEL")


def load_config() -> None:
    """Load .env from the project root (if present), then read configuration."""
    if load_dotenv is None or _PROJECT_ROOT is None:
        read_config()
        return
    env_path = os.path.join(_PROJECT_ROOT, ".env")
    if os.path.isfile(env_path):
        load_dotenv(dotenv_path=env_path)
    read_config()


def ensure_config() -> None:
    """Validate required LLM configuration and raise LLMConfigError."""
    if not _API_KEY:
        msg = (
            "Environment variable LLM_API_KEY is missing or empty. "
            "Set it in your .env file."
        )
        raise LLMConfigError(msg)
    if not _BASE_URL:
        msg = (
            "Environment variable LLM_BASE_URL is missing or empty. "
            "Set it in your .env file."
        )
        raise LLMConfigError(msg)
    if not _MODEL:
        msg = (
            "Environment variable LLM_MODEL is missing or empty. "
            "Set it in your .env file."
        )
        raise LLMConfigError(msg)


def create_chat_model(temperature: float = 0.7) -> ChatOpenAI:
    """Create the ChatOpenAI client configured for the gateway.

    Args:
        temperature: Controls response randomness (0.0-1.0).

    Returns:
        A configured langchain_openai.ChatOpenAI instance.

    Raises:
        LLMConfigError: If required environment variables are missing.
    """
    ensure_config()
    return ChatOpenAI(
        api_key=_API_KEY,
        base_url=_BASE_URL,
        model=_MODEL,
        temperature=temperature,
    )


def chat(messages, temperature=0.7):
    """Send messages to the model and return the raw completion.

    Args:
        messages: Sequence of LangChain message objects (e.g.
            langchain_core.messages.HumanMessage / SystemMessage).
        temperature: Controls response randomness (0.0-1.0).

    Returns:
        The model's response as a string.
    """
    return create_chat_model(temperature=temperature).invoke(messages).content
