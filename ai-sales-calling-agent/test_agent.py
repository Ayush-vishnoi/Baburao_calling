"""CLI test for the LangGraph sales qualification agent.

Runs an interactive, multi-turn conversation and keeps the agent state
between turns. Type "exit" to quit.

Run from the project root:
    cd ai-sales-calling-agent && python3 test_agent.py

The API key is never printed.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make the project root importable regardless of the caller's cwd.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.agent.graph import agent, initial_state
from app.agent.llm import load_config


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
            "[error] the gateway rejected the request for billing reasons:\n"
            "        the free token quota appears to be exhausted.\n"
            "        Top up / upgrade at https://apinex.bond/subscriptions and retry."
        )
    if "401" in text or "invalid_api_key" in text:
        return "[error] the gateway rejected the credentials (invalid API key)."
    if "403" in text or "forbidden" in text:
        return (
            "[error] the gateway returned 403 Forbidden. The key may be valid but "
            "the account is not permitted to use the API yet.\n"
            "        Check https://tokenharbor.ai/dashboard for account status."
        )
    if "404" in text or "model_not_found" in text:
        return "[error] the configured model was not found on the gateway."
    if "429" in text or "rate_limit" in text:
        return "[error] the gateway rate limit was hit. Wait a moment and retry."
    return f"[error] request failed: {text}"


def _print_state(state: dict) -> None:
    print("  [state]")
    for key in (
        "project_type",
        "industry",
        "requirements",
        "existing_system",
        "timeline",
        "budget",
        "customer_interest",
        "lead_status",
        "lead_score",
        "save_status",
    ):
        print(f"    {key:18} = {state.get(key)}")
    print(f"    {'messages':18} = {len(state.get('messages') or [])}")


def main() -> int:
    load_config()

    print("=" * 62)
    print("AI Sales Qualification Agent (LangGraph + APInex)")
    print("Type 'exit' to end the conversation.")
    print("=" * 62)
    print()

    from langchain_core.messages import HumanMessage

    state = initial_state()

    # Opening turn: a neutral greeting nudges the agent to introduce itself.
    state["messages"] = [HumanMessage(content="Hello.")]
    try:
        state = agent.invoke(state)
    except Exception as exc:  # noqa: BLE001
        print(_friendly_error(exc))
        return 1
    last = state["messages"][-1]
    print(f"Agent: {last.content}\n")
    _print_state(state)
    print()

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "bye"}:
            print("Ending conversation.")
            break

        state["messages"] = [*state["messages"], HumanMessage(content=user_input)]
        try:
            state = agent.invoke(state)
        except Exception as exc:  # noqa: BLE001
            print(_friendly_error(exc))
            return 1

        last = state["messages"][-1]
        print(f"\nAgent: {last.content}\n")
        _print_state(state)
        print()

    # Explicitly finalize once after the conversation ends. Ordinary turns do
    # not extract or save a lead.
    state["finalize_lead"] = True
    try:
        state = agent.invoke(state)
    except Exception as exc:  # noqa: BLE001
        print(_friendly_error(exc))
        return 1

    print("-" * 62)
    print("Qualification summary")
    print("-" * 62)
    if state.get("lead_summary"):
        print(state["lead_summary"])
    else:
        print(f"Unable to save lead: {state.get('save_error') or 'unknown error'}")
    print(f"Lead ID           : {state.get('lead_id') or 'not saved'}")
    print(f"Turns             : {len(state.get('messages') or [])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
