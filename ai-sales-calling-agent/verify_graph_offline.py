"""Offline verification of the LangGraph workflow and state persistence.

The APInex free-tier token quota is exhausted (HTTP 402), so this script
replaces the LLM call with a deterministic stub. It proves the graph wiring,
state merging, transcript growth and lead scoring work; it is NOT a substitute
for the live test.

Run: cd ai-sales-calling-agent && python3 verify_graph_offline.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import app.agent.graph as graph_module
from app.agent.graph import agent, initial_state
from langchain_core.messages import HumanMessage
from app.tools.leads import save_lead as persist_lead

TURNS = [
    "Hello.",
    "We need a customer portal web app for our logistics business.",
    "It should have shipment tracking, driver dashboards, and ERP API integration.",
    "We want to go live in about 3 months, budget around 25-30 lakh rupees.",
]

EXTRACTION = {
    "project_type": "web app",
    "industry": "logistics",
    "requirements": ["shipment tracking", "driver dashboards", "ERP API integration"],
    "existing_system": "ERP",
    "timeline": "3 months",
    "budget": "INR 25-30 lakh",
    "customer_interest": True,
    "lead_status": "qualified",
    "missing_information": [],
}


def stub_chat(messages, temperature=0.7):
    """Deterministic stand-in for app.agent.llm.chat."""
    system_text = " ".join(
        str(m.content) for m in messages if type(m).__name__ == "SystemMessage"
    )
    if "You extract a lead qualification record" in system_text:
        return __import__("json").dumps(EXTRACTION)
    return "Stub agent reply."


graph_module.chat = stub_chat
graph_module.create_chat_model = lambda **kwargs: (_ for _ in ()).throw(
    RuntimeError("structured output is unavailable in the offline check")
)

with tempfile.TemporaryDirectory() as temp_dir:
    graph_module.save_lead = lambda lead, **kwargs: persist_lead(
        lead,
        conversation_id=kwargs.get("conversation_id"),
        data_path=Path(temp_dir) / "leads.json",
    )

    state = initial_state()
    history = []

    for i, utterance in enumerate(TURNS, start=1):
        state["messages"] = [*state["messages"], HumanMessage(content=utterance)]
        state = agent.invoke(state)
        history.append(len(state["messages"]))
        print(f"--- turn {i} ---")
        print(f"  user      : {utterance}")
        print(f"  agent     : {state['messages'][-1].content}")
        print(f"  messages  : {len(state['messages'])}")
        print(f"  extracted : {state.get('qualification')}")
        print(f"  saved     : {state.get('save_status')}")

    state["finalize_lead"] = True
    state = agent.invoke(state)

print()
failures = []
if history != sorted(history) or len(set(history)) != len(history):
    failures.append(f"transcript did not grow monotonically: {history}")
expected_msgs = 2 * len(TURNS)  # one user + one agent message per turn
if history[-1] != expected_msgs:
    failures.append(f"expected {expected_msgs} messages, got {history[-1]}")
if state.get("save_status") != "saved":
    failures.append(f"lead was not saved: {state.get('save_error')}")
qualification = state.get("qualification")
if not qualification or qualification.project_type != "web app":
    failures.append("project_type was not retained")
if not qualification or not qualification.requirements:
    failures.append("requirements were not retained")
if not qualification or qualification.timeline != "3 months":
    failures.append("timeline was not retained")
if not qualification or qualification.budget != "INR 25-30 lakh":
    failures.append("budget was not retained")
if (state.get("lead_score") or 0) < 60:
    failures.append(f"lead score unexpectedly low: {state.get('lead_score')}")

if failures:
    print("FAILED:")
    for f in failures:
        print(f"  - {f}")
    sys.exit(1)

print("OK: graph runs, state persists across turns, lead score computed.")
print(f"Final lead score: {state.get('lead_score')}/100")
