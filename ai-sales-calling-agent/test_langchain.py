"""Simple test script for the LangChain agent module.

Verifies that ChatOpenAI (langchain-openai) successfully talks to the
OpenAI-compatible APInex gateway using credentials from .env.

Run from any directory:
    cd ai-sales-calling-agent && python3 test_langchain.py
"""

from __future__ import annotations

import sys

from langchain_core.messages import HumanMessage

# Ensure the project root is on the path so `import app` resolves.
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))

from app.agent.llm import chat, load_config, LLMConfigError

# Make sure .env is loaded before any request is made.
load_config()

TEST_MESSAGE = (
    "You are an AI sales assistant for an IT company. "
    "Explain in 2-3 sentences how you would start a conversation "
    "with a potential client about their software project."
)


def _friendly_error(exc: Exception) -> str:
    """Translate gateway/network errors into a readable message."""
    text = str(exc)
    if "email_verification_required" in text:
        return (
            "[error] the gateway rejected the request because the account email is "
            "not verified yet.\n"
            "        Open the confirmation link sent on signup (or request a new "
            "one) at https://tokenharbor.ai/dashboard, then retry."
        )
    if "402" in text or "billing_error" in text:
        return (
            "[error] the gateway rejected the request for billing reasons - the "
            "free token quota appears to be exhausted."
        )
    if "401" in text or "invalid_api_key" in text:
        return "[error] the gateway rejected the credentials (invalid API key)."
    if "404" in text or "model_not_found" in text:
        return "[error] the configured model was not found on the gateway."
    if "429" in text or "rate_limit" in text:
        return "[error] the gateway rate limit was hit. Wait a moment and retry."
    return f"[error] request failed: {text}"


def main() -> int:
    print("LangChain agent test (app.agent.llm).")
    try:
        response = chat([HumanMessage(content=TEST_MESSAGE)])
    except LLMConfigError as exc:
        print(f"[error] configuration error: {exc}")
        return 1
    except Exception as exc:  # noqa: BLE001
        print(_friendly_error(exc))
        return 1

    print()
    print("Response:")
    print("  " + response.replace("\n", "\n  "))
    print()
    print("SUCCESS: LangChain received a response from the gateway.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
