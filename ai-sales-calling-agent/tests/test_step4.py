"""Offline tests for structured qualification, summaries, and persistence."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from langchain_core.messages import HumanMessage
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app.agent.graph as graph_module  # noqa: E402
import app.agent.qualification as qualification_module  # noqa: E402
from app.agent.graph import agent, initial_state  # noqa: E402
from app.agent.models import LeadQualification, LeadStatus  # noqa: E402
from app.agent.qualification import (  # noqa: E402
    LeadExtractionError,
    extract_lead_qualification,
    generate_lead_summary,
)
from app.tools.leads import save_lead  # noqa: E402


def _messages(*customer_messages: str) -> list[HumanMessage]:
    return [HumanMessage(content=message) for message in customer_messages]


def _json_chat(payload: dict):
    calls = {"count": 0}

    def chat_fn(*, messages, temperature):
        calls["count"] += 1
        return json.dumps(payload)

    return chat_fn, calls


def _unsupported_model(**kwargs):
    raise RuntimeError("structured output is not supported by this test provider")


def test_lead_qualification_rejects_invalid_types_and_unknown_keys():
    with pytest.raises(ValidationError):
        LeadQualification.model_validate({"customer_interest": "yes"})
    with pytest.raises(ValidationError):
        LeadQualification.model_validate({"unexpected": "value"})


def test_native_structured_output_is_preferred_when_available():
    class Structured:
        def invoke(self, messages):
            return {
                "project_type": "mobile app",
                "industry": "healthcare",
                "requirements": ["appointment booking", "reminders"],
                "existing_system": "legacy scheduling system",
                "timeline": "four months",
                "budget": "$80,000",
                "customer_interest": True,
                "lead_status": "qualified",
                "missing_information": [],
            }

    class Model:
        def with_structured_output(self, schema):
            assert schema is LeadQualification
            return Structured()

    lead = extract_lead_qualification(
        _messages(
            "We need a mobile app for our healthcare business.",
            "It should book appointments and send reminders.",
            "We have a legacy scheduling system, need it in four months, and can spend $80,000.",
            "We are interested and want to move forward.",
        ),
        model_factory=lambda **kwargs: Model(),
        chat_fn=lambda **kwargs: pytest.fail("fallback should not be called"),
    )

    assert lead.project_type == "mobile app"
    assert lead.requirements == ["appointment booking", "reminders"]
    assert lead.customer_interest is True
    assert lead.lead_status is LeadStatus.QUALIFIED


def test_complete_project_information_is_extracted_with_json_fallback():
    payload = {
        "project_type": "web app",
        "industry": "logistics",
        "requirements": ["shipment tracking", "driver dashboard"],
        "existing_system": "an ERP",
        "timeline": "three months",
        "budget": "INR 25-30 lakh",
        "customer_interest": True,
        "lead_status": "qualified",
        "missing_information": [],
    }
    chat_fn, calls = _json_chat(payload)

    lead = extract_lead_qualification(
        _messages(
            "We need a web app for our logistics company.",
            "It needs shipment tracking and a driver dashboard.",
            "We already use an ERP. We need it in three months and our budget is INR 25-30 lakh.",
            "We are interested and ready to start.",
        ),
        chat_fn=chat_fn,
        model_factory=_unsupported_model,
    )

    assert calls["count"] == 1
    assert lead.model_dump(mode="json") == payload


def test_missing_budget_and_unknown_timeline_are_not_invented():
    payload = {
        "project_type": "website",
        "industry": "education",
        "requirements": ["course catalogue"],
        "existing_system": None,
        "timeline": "unknown",
        "budget": "not provided",
        "customer_interest": True,
        "lead_status": "interested",
        "missing_information": [],
    }
    lead = extract_lead_qualification(
        _messages("We want an education website with a course catalogue.", "We are interested."),
        chat_fn=_json_chat(payload)[0],
        model_factory=_unsupported_model,
    )

    assert lead.budget is None
    assert lead.timeline is None
    assert "budget" in lead.missing_information
    assert "timeline" in lead.missing_information
    assert lead.lead_status is LeadStatus.INTERESTED


def test_customer_not_interested_requires_clear_evidence():
    payload = {
        "project_type": None,
        "industry": None,
        "requirements": [],
        "existing_system": None,
        "timeline": None,
        "budget": None,
        "customer_interest": False,
        "lead_status": "not_interested",
        "missing_information": [],
    }
    lead = extract_lead_qualification(
        _messages("Thanks, but we are not interested in a project."),
        chat_fn=_json_chat(payload)[0],
        model_factory=_unsupported_model,
    )
    assert lead.customer_interest is False
    assert lead.lead_status is LeadStatus.NOT_INTERESTED
    assert lead.missing_information == []


def test_malformed_model_output_is_rejected_after_one_retry():
    responses = iter(["not json", "```json\n{\"budget\": 7}\n```"])

    def chat_fn(*, messages, temperature):
        return next(responses)

    with pytest.raises(LeadExtractionError):
        extract_lead_qualification(
            _messages("We are exploring a web project."),
            chat_fn=chat_fn,
            model_factory=_unsupported_model,
        )


def test_explicit_budget_refusal_is_preserved_without_a_budget_value():
    payload = {
        "project_type": "automation",
        "industry": None,
        "requirements": ["invoice processing"],
        "existing_system": None,
        "timeline": "this quarter",
        "budget": None,
        "customer_interest": True,
        "lead_status": "interested",
        "missing_information": [],
    }
    lead = extract_lead_qualification(
        _messages(
            "We want invoice-processing automation.",
            "We need it this quarter and are interested, but we prefer not to disclose our budget.",
        ),
        chat_fn=_json_chat(payload)[0],
        model_factory=_unsupported_model,
    )

    assert lead.budget is None
    assert any("budget" in item and "declined" in item for item in lead.missing_information)


def test_polite_noncommittal_customer_is_not_qualified():
    payload = {
        "project_type": "web app",
        "industry": "retail",
        "requirements": ["inventory search"],
        "existing_system": None,
        "timeline": "six months",
        "budget": "$40,000",
        "customer_interest": True,
        "lead_status": "qualified",
        "missing_information": [],
    }
    lead = extract_lead_qualification(
        _messages(
            "We need a retail web app with inventory search.",
            "It could be delivered in six months and we have $40,000 in mind.",
            "Thanks for the information. We will think about it.",
        ),
        chat_fn=_json_chat(payload)[0],
        model_factory=_unsupported_model,
    )

    assert lead.customer_interest is None
    assert lead.lead_status is LeadStatus.NEW


def test_duplicate_saves_update_one_conversation_record(tmp_path):
    path = tmp_path / "data" / "leads.json"
    lead = LeadQualification(
        project_type="web app",
        requirements=["portal"],
        timeline="two months",
        budget="$10,000",
        customer_interest=True,
        lead_status=LeadStatus.QUALIFIED,
    )
    first = save_lead(lead, conversation_id="conversation-1", data_path=path)
    second = save_lead(
        lead.model_copy(update={"budget": "$12,000"}),
        conversation_id="conversation-1",
        data_path=path,
    )

    records = json.loads(path.read_text())
    assert first["success"] is True
    assert second["success"] is True
    assert first["lead_id"] == second["lead_id"]
    assert len(records) == 1
    assert records[0]["qualification"]["budget"] == "$12,000"


def test_corrupt_json_is_preserved_and_save_returns_controlled_error(tmp_path):
    path = tmp_path / "leads.json"
    original = "{this is not valid JSON"
    path.write_text(original)

    result = save_lead(LeadQualification(), data_path=path)

    assert result["success"] is False
    assert "malformed JSON" in result["error"]
    assert path.read_text() == original


def test_summary_is_deterministic_and_contains_only_validated_facts():
    lead = LeadQualification(
        project_type="mobile app",
        industry="healthcare",
        requirements=["booking"],
        timeline="four months",
        customer_interest=True,
        lead_status=LeadStatus.INTERESTED,
        missing_information=["budget"],
    )
    summary = generate_lead_summary(lead)

    assert "mobile app" in summary
    assert "healthcare" in summary
    assert "$" not in summary
    assert "Ask for the expected budget range." in summary


def test_normal_conversational_turn_does_not_save(monkeypatch):
    save_calls = {"count": 0}

    def fail_if_saved(*args, **kwargs):
        save_calls["count"] += 1
        pytest.fail("normal turns must not save a lead")

    monkeypatch.setattr(graph_module, "chat", lambda **kwargs: "What would you like to build?")
    monkeypatch.setattr(graph_module, "save_lead", fail_if_saved)
    state = initial_state()
    state["messages"] = [HumanMessage(content="Hello")]

    result = agent.invoke(state)

    assert len(result["messages"]) == 2
    assert result["save_status"] is None
    assert save_calls["count"] == 0


def test_explicit_finalization_extracts_and_saves_once(monkeypatch):
    calls = {"extract": 0, "save": 0}
    expected = LeadQualification(
        project_type="web app",
        requirements=["customer portal"],
        timeline="three months",
        budget="$20,000",
        customer_interest=True,
        lead_status=LeadStatus.QUALIFIED,
    )

    def fake_extract(messages, *, chat_fn, model_factory):
        calls["extract"] += 1
        return expected

    def fake_save(lead, **kwargs):
        calls["save"] += 1
        return {"success": True, "lead_id": "lead-1", "created": True}

    monkeypatch.setattr(graph_module, "extract_lead_qualification", fake_extract)
    monkeypatch.setattr(graph_module, "save_lead", fake_save)
    state = initial_state()
    state["messages"] = [HumanMessage(content="We need a customer portal web app.")]
    state["finalize_lead"] = True

    result = agent.invoke(state)
    assert result["save_status"] == "saved"
    assert result["lead_id"] == "lead-1"
    assert result["lead_summary"]
    assert calls == {"extract": 1, "save": 1}

    # A repeated finalization request for the same state is idempotent.
    result["finalize_lead"] = True
    repeated = agent.invoke(result)
    assert repeated["save_status"] == "saved"
    assert calls == {"extract": 1, "save": 1}


def test_finalization_error_does_not_save_invalid_lead(monkeypatch):
    save_calls = {"count": 0}

    def fail_extract(*args, **kwargs):
        raise LeadExtractionError("invalid JSON")

    monkeypatch.setattr(graph_module, "extract_lead_qualification", fail_extract)
    monkeypatch.setattr(
        graph_module,
        "save_lead",
        lambda *args, **kwargs: save_calls.__setitem__("count", save_calls["count"] + 1),
    )
    state = initial_state()
    state["messages"] = [HumanMessage(content="Please prepare the summary.")]
    state["request_summary"] = True

    result = agent.invoke(state)

    assert result["save_status"] == "error"
    assert result["qualification"] is None
    assert save_calls["count"] == 0
