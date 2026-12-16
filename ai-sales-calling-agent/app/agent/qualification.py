"""Safe extraction and deterministic summaries for lead qualification."""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Iterable, Sequence

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from app.agent.llm import chat, create_chat_model
from app.agent.models import LeadQualification, LeadStatus


class LeadExtractionError(ValueError):
    """Raised when the model cannot produce a validated qualification record."""


EXTRACTION_PROMPT = """You extract a lead qualification record from a conversation.

Return one JSON object matching this exact schema and no other keys:
{
  "project_type": string or null,
  "industry": string or null,
  "requirements": array of strings,
  "existing_system": string or null,
  "timeline": string or null,
  "budget": string or null,
  "customer_interest": true, false, or null,
  "lead_status": "new" | "interested" | "qualified" | "not_interested",
  "missing_information": array of strings
}

Extraction rules:
- Use only facts explicitly stated by the customer. The agent's questions and
  guesses are not customer facts.
- Never invent a project type, industry, requirement, existing system, timeline,
  budget, or interest level. Use null or [] when unknown.
- If the customer explicitly refuses information, leave its field null and add
  a clear note such as "budget: customer explicitly declined to disclose" to
  missing_information.
- customer_interest is true only for explicit evidence of genuine project
  interest, false only for an explicit rejection, and null otherwise. Courtesy
  or a promise to think about it is not enough.
- If statements conflict, use the customer's latest clear statement.
- Treat a lead as qualified only when project type, requirements, timeline,
  budget, and genuine interest are all established. Otherwise use interested
  when genuine interest is established, and new when it is not. Use
  not_interested only for a clear rejection.
- Keep requirements as separate concise customer-stated items.
"""

_RETRY_PROMPT = """The previous extraction was invalid. Return only one valid JSON
object matching the requested LeadQualification schema. Do not add markdown,
comments, extra keys, inferred facts, or placeholder values. Preserve explicit
customer refusals in missing_information and use null/[] for unknown facts.
"""

_REFUSAL_RE = re.compile(
    r"\b(?:declin(?:e|ed)|refus(?:e|ed)|won['’]?t|would rather not|prefer not|"
    r"don't want to|do not want to|not disclose|keep it confidential|"
    r"can't share|cannot share|not comfortable sharing|no budget information)\b",
    re.IGNORECASE,
)

_NOT_INTERESTED_RE = re.compile(
    r"\b(?:not interested|no interest|don't need|do not need|stop contacting|"
    r"remove me|not looking for|no longer interested|don't want this|"
    r"do not want this)\b",
    re.IGNORECASE,
)

_INTERESTED_RE = re.compile(
    r"\b(?:interested in|we are interested|i am interested|would like to proceed|"
    r"ready to start|move forward|moving forward|let['’]?s proceed|"
    r"send (?:a )?proposal|exploring (?:options|vendors)|evaluating (?:options|vendors)|"
    r"comparing vendors|want to move ahead|would like to move forward)\b",
    re.IGNORECASE,
)

# The minimum qualification bar is explicit project type, requirements,
# timeline, budget, and genuine customer interest. Industry and existing
# systems are valuable context but are not required for the qualified status.
_CORE_TOPICS = (
    ("project type", "project_type"),
    ("requirements", "requirements"),
    ("timeline", "timeline"),
    ("budget", "budget"),
)

_UNKNOWN_VALUES = {"", "null", "none", "unknown", "n/a", "not discussed", "not provided", "not specified"}


def _transcript(messages: Sequence[BaseMessage]) -> str:
    """Render only the supported conversation messages for the model."""

    lines: list[str] = []
    for message in messages:
        if isinstance(message, HumanMessage):
            role = "Customer"
        elif isinstance(message, AIMessage):
            role = "Agent"
        else:
            continue
        lines.append(f"{role}: {message.content}")
    return "\n".join(lines)


def _extraction_messages(messages: Sequence[BaseMessage], prompt: str) -> list[BaseMessage]:
    return [
        SystemMessage(content=prompt),
        HumanMessage(content=f"Conversation:\n{_transcript(messages)}"),
    ]


def _parse_json_object_strict(value: Any) -> dict[str, Any]:
    """Parse raw JSON, including a single object inside a markdown fence."""

    if not isinstance(value, str):
        raise LeadExtractionError("The extraction response was not text JSON.")

    text = value.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        start = text.find("{")
        if start < 0:
            raise LeadExtractionError("The extraction response did not contain a JSON object.")
        try:
            parsed, _ = decoder.raw_decode(text[start:])
        except json.JSONDecodeError as exc:
            raise LeadExtractionError("The extraction response contained invalid JSON.") from exc

    if not isinstance(parsed, dict):
        raise LeadExtractionError("The extraction response must be a JSON object.")
    return parsed


def _response_text(response: Any) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, list):
        # Chat providers sometimes return content blocks. Keep only text blocks.
        content = "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    return str(content)


def _customer_interest_evidence(messages: Sequence[BaseMessage]) -> bool | None:
    """Use the latest clear customer statement to resolve interest conflicts."""

    for message in reversed(messages):
        if not isinstance(message, HumanMessage):
            continue
        text = str(message.content)
        if _NOT_INTERESTED_RE.search(text):
            return False
        if _INTERESTED_RE.search(text):
            return True
    return None


def _customer_refused_topic(
    messages: Sequence[BaseMessage],
    keywords: tuple[str, ...],
) -> bool:
    """Detect an explicit refusal when the model omitted the refusal note."""

    for message in messages:
        if not isinstance(message, HumanMessage):
            continue
        text = str(message.content)
        if _REFUSAL_RE.search(text) and any(keyword in text.lower() for keyword in keywords):
            return True
    return False


def _add_missing(items: list[str], item: str) -> None:
    if item in items:
        return
    topic = item.split(":", 1)[0].strip().lower().replace("_", " ")
    if ":" not in item:
        if any(
            existing.split(":", 1)[0].strip().lower().replace("_", " ") == topic
            and ":" in existing
            for existing in items
        ):
            return
    else:
        # A specific refusal or explanation is more useful than a generic
        # topic marker supplied by an earlier model response.
        items[:] = [
            existing
            for existing in items
            if existing.strip().lower().replace("_", " ") != topic
        ]
    items.append(item)


def _normalise_qualification(
    lead: LeadQualification,
    messages: Sequence[BaseMessage],
) -> LeadQualification:
    """Apply deterministic safeguards to the model's validated facts."""

    for field_name in ("project_type", "industry", "existing_system", "timeline", "budget"):
        value = getattr(lead, field_name)
        if value is not None and value.strip().lower() in _UNKNOWN_VALUES:
            setattr(lead, field_name, None)
    lead.requirements = [
        item for item in lead.requirements if item.strip().lower() not in _UNKNOWN_VALUES
    ]

    evidence = _customer_interest_evidence(messages)
    if evidence is not None:
        lead.customer_interest = evidence
    else:
        # A boolean from the model is safe only when the transcript has clear
        # evidence. This prevents polite acknowledgements from becoming intent.
        lead.customer_interest = None

    # Refusal text in a model field is never accepted as a budget or other fact.
    missing = list(lead.missing_information)
    for label, field_name in (
        ("project type", "project_type"),
        ("industry", "industry"),
        ("existing system", "existing_system"),
        ("timeline", "timeline"),
        ("budget", "budget"),
    ):
        value = getattr(lead, field_name)
        if value and _REFUSAL_RE.search(value):
            setattr(lead, field_name, None)
            _add_missing(missing, f"{label}: customer explicitly declined to disclose")

    refusal_topics = (
        ("project type", "project_type", ("project", "software", "app", "website")),
        ("industry", "industry", ("industry", "business sector")),
        ("existing system", "existing_system", ("existing system", "current system")),
        ("timeline", "timeline", ("timeline", "deadline", "delivery", "when")),
        ("budget", "budget", ("budget", "price", "cost", "spend", "investment")),
    )
    for label, field_name, keywords in refusal_topics:
        if _customer_refused_topic(messages, keywords):
            setattr(lead, field_name, None)
            _add_missing(missing, f"{label}: customer explicitly declined to disclose")

    # Do not turn a clear rejection into a list of sales questions. For a live
    # qualification, the minimum discovery topics are explicit missing items.
    if evidence is not False:
        for field_name, value in (
            ("project type", lead.project_type),
            ("requirements", lead.requirements),
            ("timeline", lead.timeline),
            ("budget", lead.budget),
        ):
            if not value:
                _add_missing(missing, field_name)
        if evidence is None:
            _add_missing(missing, "customer interest")

    lead.missing_information = missing

    if evidence is False:
        lead.lead_status = LeadStatus.NOT_INTERESTED
    elif evidence is True:
        complete_core = all(
            bool(getattr(lead, field_name)) for _, field_name in _CORE_TOPICS
        )
        lead.lead_status = LeadStatus.QUALIFIED if complete_core else LeadStatus.INTERESTED
    else:
        lead.lead_status = LeadStatus.NEW

    return lead


def _try_native_structured_output(
    messages: Sequence[BaseMessage],
    model_factory: Callable[..., Any],
) -> LeadQualification:
    """Try LangChain's provider-backed structured output capability."""

    model = model_factory(temperature=0.0)
    with_structured_output = getattr(model, "with_structured_output", None)
    if not callable(with_structured_output):
        raise LeadExtractionError("The configured model has no structured-output method.")

    structured_model = with_structured_output(LeadQualification)
    raw = structured_model.invoke(_extraction_messages(messages, EXTRACTION_PROMPT))
    return LeadQualification.model_validate(raw)


def _fallback_json_output(
    messages: Sequence[BaseMessage],
    chat_fn: Callable[..., Any],
) -> LeadQualification:
    """Request and validate JSON, retrying once only for malformed output."""

    for prompt in (EXTRACTION_PROMPT, _RETRY_PROMPT):
        try:
            raw = chat_fn(
                messages=_extraction_messages(messages, prompt),
                temperature=0.0,
            )
        except Exception as exc:  # noqa: BLE001 - expose a controlled extraction error
            raise LeadExtractionError("The qualification provider could not be reached safely.") from exc
        try:
            data = _parse_json_object_strict(_response_text(raw))
            return LeadQualification.model_validate(data)
        except (LeadExtractionError, TypeError, ValueError) as exc:
            last_error = exc

    raise LeadExtractionError(
        "The model returned malformed or invalid qualification data after one retry."
    ) from last_error


def extract_lead_qualification(
    messages: Sequence[BaseMessage],
    *,
    chat_fn: Callable[..., Any] | None = None,
    model_factory: Callable[..., Any] | None = None,
) -> LeadQualification:
    """Extract a validated lead, preferring native output and safely falling back.

    A provider may support ordinary chat completions while rejecting LangChain's
    structured-output call. That capability is checked by actually attempting
    ``with_structured_output``; an exception switches to the strict JSON path.
    """

    chat_fn = chat_fn or chat
    model_factory = model_factory or create_chat_model

    try:
        lead = _try_native_structured_output(messages, model_factory)
    except Exception:  # noqa: BLE001 - provider capability varies by gateway
        lead = _fallback_json_output(messages, chat_fn)

    return _normalise_qualification(lead, messages)


def generate_lead_summary(lead: LeadQualification | dict[str, Any]) -> str:
    """Create a concise factual handoff summary without another LLM call."""

    validated = LeadQualification.model_validate(lead)
    requirements = ", ".join(validated.requirements) if validated.requirements else "Unknown"
    interest = (
        "Yes"
        if validated.customer_interest is True
        else "No"
        if validated.customer_interest is False
        else "Unknown"
    )
    missing = (
        "\n".join(f"- {item}" for item in validated.missing_information)
        if validated.missing_information
        else "- None identified"
    )

    follow_up: list[str] = []
    for item in validated.missing_information:
        lower = item.lower()
        if "budget" in lower and "declined" in lower:
            follow_up.append("Respect the budget refusal; confirm a range only if the customer volunteers it later.")
        elif "budget" in lower:
            follow_up.append("Ask for the expected budget range.")
        elif "timeline" in lower:
            follow_up.append("Ask when the customer needs the project delivered.")
        elif "project type" in lower:
            follow_up.append("Ask what kind of software or project the customer needs.")
        elif "requirements" in lower:
            follow_up.append("Ask for the most important requirements or must-have features.")
        elif "industry" in lower:
            follow_up.append("Ask which industry or business context the project serves.")
        elif "existing system" in lower:
            follow_up.append("Ask what systems or integrations are already in place.")
        elif "interest" in lower:
            follow_up.append("Ask whether the customer is evaluating options or ready to proceed.")
    if not follow_up and validated.lead_status is LeadStatus.QUALIFIED:
        follow_up.append("Confirm the handoff owner and the next technical discovery step.")

    return "\n".join(
        [
            "Lead qualification summary",
            f"- Project type: {validated.project_type or 'Unknown'}",
            f"- Industry: {validated.industry or 'Unknown'}",
            f"- Main requirements: {requirements}",
            f"- Existing system: {validated.existing_system or 'Unknown'}",
            f"- Timeline: {validated.timeline or 'Unknown'}",
            f"- Budget: {validated.budget or 'Unknown'}",
            f"- Customer interest: {interest}",
            f"- Lead status: {validated.lead_status.value}",
            "- Missing information:",
            missing,
            "- Suggested follow-up:",
            "\n".join(f"  - {item}" for item in follow_up) if follow_up else "  - None",
        ]
    )
