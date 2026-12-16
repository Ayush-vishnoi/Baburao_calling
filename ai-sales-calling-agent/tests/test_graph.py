"""Unit tests for the LangGraph sales qualification agent.

These tests never touch the network: the LLM call is replaced with a
deterministic stub, so the suite runs offline and in CI.

Run: cd ai-sales-calling-agent && pytest -q
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

# Make the project root importable regardless of the caller's cwd.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app.agent.graph as graph_module  # noqa: E402
from app.agent.graph import (  # noqa: E402
    _clean,
    _parse_json_object,
    initial_state,
    score_lead,
)
from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

FULL_EXTRACTION = {
    "project_type": "web app",
    "requirements": "shipment tracking, driver dashboards",
    "timeline": "3 months",
    "budget": "INR 25-30 lakh",
    "customer_interest": "ready to start",
}


@pytest.fixture()
def stub_agent(monkeypatch):
    """Patch the graph's LLM call with a deterministic stub.

    The returned dict can be mutated to control the stubbed extraction
    payload, e.g. ``stub_agent["extraction"] = {}`` to simulate a model
    that could not extract any facts.
    """
    replies = [
        "Hello! I'm Alex from the IT team. What are you looking to build?",
        "A customer portal web app for logistics — that sounds like a good fit.",
        "Got it. When would you like to go live?",
        "Thanks. Could you share your budget range?",
    ]
    state = {"reply_index": 0, "extraction": dict(FULL_EXTRACTION)}

    def stub_chat(messages, temperature=0.7):
        system_text = " ".join(
            str(m.content) for m in messages if type(m).__name__ == "SystemMessage"
        )
        if "You extract structured sales qualification data" in system_text:
            return json.dumps(state["extraction"])
        index = min(state["reply_index"], len(replies) - 1)
        state["reply_index"] += 1
        return replies[index]

    monkeypatch.setattr(graph_module, "chat", stub_chat)
    return state


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

class TestParseJsonObject:
    def test_parses_plain_json(self):
        assert _parse_json_object('{"a": 1}') == {"a": 1}

    def test_strips_markdown_fences(self):
        assert _parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}

    def test_extracts_embedded_object(self):
        assert _parse_json_object('Here you go: {"a": 1} - done') == {"a": 1}

    def test_returns_empty_dict_on_garbage(self):
        assert _parse_json_object("no json at all") == {}


class TestClean:
    @pytest.mark.parametrize(
        "value",
        [None, "", "   ", "null", "None", "unknown", "N/A", "not discussed", 42, []],
    )
    def test_normalises_to_none(self, value):
        assert _clean(value) is None

    def test_keeps_real_value(self):
        assert _clean("  3 months  ") == "3 months"


# ---------------------------------------------------------------------------
# Lead scoring
# ---------------------------------------------------------------------------

class TestScoreLead:
    def test_empty_state_scores_zero(self):
        assert score_lead(initial_state()) == 0

    def test_full_state_scores_100(self):
        state = initial_state()
        state.update(
            project_type="web app",
            requirements="tracking",
            timeline="3 months",
            budget="INR 25 lakh",
            customer_interest="ready to start",
        )
        assert score_lead(state) == 100

    def test_score_is_capped_at_100(self):
        state = initial_state()
        state.update(
            project_type="web app",
            requirements="tracking",
            timeline="3 months",
            budget="INR 25 lakh",
            customer_interest="ready to start immediately",
        )
        assert score_lead(state) <= 100

    def test_partial_state_scores_between_zero_and_max(self):
        state = initial_state()
        state["project_type"] = "mobile app"
        assert 0 < score_lead(state) < 100

    def test_comparing_vendors_ranks_below_ready_to_start(self):
        base = {
            "project_type": "web app",
            "requirements": "tracking",
            "timeline": "3 months",
            "budget": "INR 25 lakh",
        }
        ready = score_lead({**base, "customer_interest": "ready to start"})
        comparing = score_lead({**base, "customer_interest": "comparing vendors"})
        assert ready > comparing


# ---------------------------------------------------------------------------
# Graph behaviour
# ---------------------------------------------------------------------------

class TestGraph:
    def test_initial_state_is_empty(self):
        state = initial_state()
        assert state["messages"] == []
        assert state["lead_score"] is None

    def test_normal_turn_appends_reply_without_extracting_or_saving(self, stub_agent):
        state = initial_state()
        state["messages"] = [HumanMessage(content="Hi.")]

        result = graph_module.agent.invoke(state)

        assert isinstance(result["messages"][-1], AIMessage)
        assert len(result["messages"]) == 2
        assert result["qualification"] is None
        assert result["project_type"] is None
        assert result["save_status"] is None

    def test_transcript_grows_monotonically_over_turns(self, stub_agent):
        state = initial_state()
        sizes = []
        for utterance in ["Hi.", "We need a web app.", "Timeline is 3 months."]:
            state["messages"] = [
                *state["messages"],
                HumanMessage(content=utterance),
            ]
            state = graph_module.agent.invoke(state)
            sizes.append(len(state["messages"]))

        assert sizes == sorted(sizes)
        assert len(set(sizes)) == len(sizes)
        assert sizes[-1] == 6

    def test_agent_never_reinvents_missing_facts(self, stub_agent):
        # The model extracted nothing -> nothing must be invented.
        stub_agent["extraction"] = {}

        state = initial_state()
        state["messages"] = [HumanMessage(content="Hi.")]

        result = graph_module.agent.invoke(state)

        assert result["budget"] is None
        assert result["project_type"] is None
        assert result["lead_score"] is None

    def test_normal_turns_do_not_create_stale_qualification(self, stub_agent):
        state = initial_state()
        state["messages"] = [HumanMessage(content="Hi.")]
        state = graph_module.agent.invoke(state)

        # Extraction is intentionally deferred until explicit finalization.
        stub_agent["extraction"] = {}
        state["messages"] = [*state["messages"], HumanMessage(content="Anything else?")]
        result = graph_module.agent.invoke(state)

        assert result["qualification"] is None
        assert result["save_status"] is None
