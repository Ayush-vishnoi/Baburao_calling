"""Minimal test for the OpenAI-compatible APInex LLM gateway.

Reads LLM_API_KEY, LLM_BASE_URL and LLM_MODEL from .env (python-dotenv),
connects via the OpenAI Python SDK, and sends a connectivity test message.
No API key is ever printed.

Requirements: pip install openai python-dotenv
Run:   python test_gateway.py
"""

from __future__ import annotations

import os
import sys
import urllib.parse

from openai import APIConnectionError, AuthenticationError, NotFoundError
from openai import OpenAI as _OpenAI
from openai._exceptions import OpenAIError

# Resolve the .env file relative to this script so the test runs from any cwd.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ENV_PATH = os.path.join(_SCRIPT_DIR, ".env")

try:
    from dotenv import load_dotenv

    load_dotenv(dotenv_path=_ENV_PATH)
except ImportError:
    load_dotenv = None  # noqa: F811

# --- Configuration ---
API_KEY = os.getenv("LLM_API_KEY")
BASE_URL = os.getenv("LLM_BASE_URL")
MODEL = os.getenv("LLM_MODEL")

TEST_MESSAGE = (
    "Hello. This is a connectivity test for my AI Sales Calling Agent. "
    "Reply with exactly: APInex gateway connection successful."
)

def _validate_config() -> None:
    if not API_KEY:
        print(
            "[error] environment variable LLM_API_KEY is missing or empty. "
            "Set it in your .env file and run again."
        )
        sys.exit(1)

    if not BASE_URL:
        print(
            "[error] environment variable LLM_BASE_URL is missing or empty. "
            "Set it in your .env file and run again."
        )
        sys.exit(1)

    try:
        urllib.parse.urlparse(BASE_URL)
    except Exception as exc:  # noqa: BLE001
        print(
            f"[error] LLM_BASE_URL '{BASE_URL}' is not a valid URL: {exc}"
        )
        sys.exit(1)

    if not MODEL:
        print(
            "[error] environment variable LLM_MODEL is missing or empty. "
            "Set it in your .env file and run again."
        )
        sys.exit(1)


def _client() -> _OpenAI:
    return _OpenAI(api_key=API_KEY, base_url=BASE_URL)


def main() -> int:
    print("LLM gateway configuration:")
    print(f"  API key:        {'configured' if API_KEY else 'missing'}")
    print(f"  Base URL:       {BASE_URL}")
    print(f"  Model:          {MODEL}")
    print()

    _validate_config()

    print(f"Calling chat/completions ({MODEL}) on {BASE_URL} ...")
    try:
        client = _client()
        completion = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": "You are a connectivity test assistant."},
                {"role": "user", "content": TEST_MESSAGE},
            ],
        )
    except AuthenticationError as exc:
        print(f"[error] invalid credentials: {exc}")
        return 1
    except NotFoundError as exc:
        print(f"[error] model not found ({MODEL}): {exc}")
        return 1
    except OpenAIError as exc:
        text = str(exc)
        if "email_verification_required" in text:
            print(
                "[error] the gateway rejected the request because the account email "
                "is not verified yet.\n"
                "        Open the confirmation link sent on signup (or request a new "
                "one) at https://tokenharbor.ai/dashboard, then retry."
            )
            return 1
        if "402" in text or "billing_error" in text:
            print(
                "[error] the gateway rejected the request for billing reasons:\n"
                "        the free token quota appears to be exhausted."
            )
            return 1
        print(f"[error] gateway error: {exc}")
        return 1
    except APIConnectionError as exc:
        print(f"[error] failed to connect to the gateway at {BASE_URL}: {exc}")
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"[error] unexpected error: {exc}")
        return 1

    try:
        reply = completion.choices[0].message.content
    except (IndexError, AttributeError) as exc:
        print(f"[error] could not parse the response: {exc}")
        return 1

    print()
    print("Response:")
    print(f"  {reply}")
    print()
    expected = "APInex gateway connection successful."
    if reply and reply.strip() == expected:
        print("SUCCESS: the gateway replied with the exact expected message.")
        return 0
    print(
        "Note: the gateway returned a message, but it did not match the expected "
        "reply verbatim."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
