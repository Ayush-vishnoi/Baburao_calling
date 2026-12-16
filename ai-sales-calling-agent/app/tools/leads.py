"""Validated local persistence tools for qualified leads."""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from filelock import FileLock, Timeout
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict

from app.agent.models import LeadQualification
from app.agent.qualification import generate_lead_summary as _generate_lead_summary


DEFAULT_LEADS_FILE = Path(__file__).resolve().parents[2] / "data" / "leads.json"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _error(message: str) -> dict[str, Any]:
    return {"success": False, "lead_id": None, "created": False, "error": message}


def _load_records(path: Path) -> tuple[list[dict[str, Any]] | None, str | None]:
    if not path.exists():
        return [], None
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None, "Could not read the lead data file."
    if not text.strip():
        return [], None

    try:
        raw = json.loads(text)
    except json.JSONDecodeError:
        return None, "The lead data file contains malformed JSON; no changes were made."

    if isinstance(raw, dict) and isinstance(raw.get("leads"), list):
        raw = raw["leads"]
    if not isinstance(raw, list):
        return None, "The lead data file has an invalid format; no changes were made."

    records: list[dict[str, Any]] = []
    for record in raw:
        if not isinstance(record, dict) or not isinstance(record.get("lead_id"), str):
            return None, "The lead data file contains an invalid record; no changes were made."
        try:
            qualification = LeadQualification.model_validate(record.get("qualification"))
        except (TypeError, ValueError):
            return None, "The lead data file contains an invalid qualification; no changes were made."
        cleaned = dict(record)
        cleaned["qualification"] = qualification.model_dump(mode="json")
        records.append(cleaned)
    return records, None


def _atomic_write(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = temporary.name
            json.dump(records, temporary, indent=2, ensure_ascii=False)
            temporary.write("\n")
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path:
            try:
                os.unlink(temporary_path)
            except OSError:
                pass


def save_lead(
    lead: LeadQualification | dict[str, Any],
    *,
    lead_id: str | None = None,
    conversation_id: str | None = None,
    data_path: str | os.PathLike[str] = DEFAULT_LEADS_FILE,
    file_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Validate and atomically create or update one local lead record.

    An explicit ``lead_id`` wins. If it is absent, ``conversation_id`` provides
    the safe repeat-save key. Project details are never used to merge records.
    """

    try:
        validated = LeadQualification.model_validate(lead)
    except (TypeError, ValueError):
        return _error("The lead qualification is invalid; it was not saved.")

    if lead_id is not None and (not isinstance(lead_id, str) or not lead_id.strip()):
        return _error("The lead ID is invalid; the lead was not saved.")
    if conversation_id is not None and (
        not isinstance(conversation_id, str) or not conversation_id.strip()
    ):
        return _error("The conversation ID is invalid; the lead was not saved.")

    try:
        path = Path(file_path if file_path is not None else data_path).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        # LiveKit jobs use separate processes. Lock a stable sibling, not the
        # JSON file's inode, because atomic replacement changes that inode.
        with FileLock(path.with_name(f".{path.name}.lock"), timeout=5):
            return _upsert(path, validated, lead_id, conversation_id)
    except (OSError, RuntimeError, Timeout):
        return _error("Could not lock the lead data file; no successful save was reported.")


def _upsert(
    path: Path,
    validated: LeadQualification,
    lead_id: str | None,
    conversation_id: str | None,
) -> dict[str, Any]:
    records, load_error = _load_records(path)
    if load_error:
        return _error(load_error)
    assert records is not None

    existing_index: int | None = None
    if lead_id:
        existing_index = next(
            (index for index, record in enumerate(records) if record.get("lead_id") == lead_id),
            None,
        )
    elif conversation_id:
        existing_index = next(
            (
                index
                for index, record in enumerate(records)
                if record.get("conversation_id") == conversation_id
            ),
            None,
        )

    timestamp = _now()
    if existing_index is None:
        record = {
            "lead_id": lead_id or str(uuid.uuid4()),
            "conversation_id": conversation_id,
            "created_at": timestamp,
            "updated_at": timestamp,
            "qualification": validated.model_dump(mode="json"),
        }
        records.append(record)
        created = True
    else:
        record = dict(records[existing_index])
        record["updated_at"] = timestamp
        if conversation_id is not None:
            record["conversation_id"] = conversation_id
        record["qualification"] = validated.model_dump(mode="json")
        records[existing_index] = record
        created = False

    try:
        _atomic_write(path, records)
    except (OSError, TypeError, ValueError):
        return _error("The lead could not be written; no successful save was reported.")

    return {
        "success": True,
        "lead_id": record["lead_id"],
        "created": created,
        "record": record,
    }


class SaveLeadToolInput(BaseModel):
    """Validated arguments exposed when the save function is bound as a tool."""

    model_config = ConfigDict(extra="forbid")

    qualification: LeadQualification
    lead_id: str | None = None
    conversation_id: str | None = None


def _save_lead_tool(
    qualification: LeadQualification,
    lead_id: str | None = None,
    conversation_id: str | None = None,
) -> dict[str, Any]:
    return save_lead(
        qualification,
        lead_id=lead_id,
        conversation_id=conversation_id,
    )


save_lead_tool = StructuredTool.from_function(
    func=_save_lead_tool,
    name="save_lead",
    description="Validate and save a lead qualification record without exposing customer details.",
    args_schema=SaveLeadToolInput,
)


def generate_lead_summary(lead: LeadQualification | dict[str, Any]) -> str:
    """Expose the deterministic summary generator from the tools namespace."""

    return _generate_lead_summary(lead)


class GenerateLeadSummaryToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    qualification: LeadQualification


def _generate_lead_summary_tool(qualification: LeadQualification) -> str:
    return generate_lead_summary(qualification)


generate_lead_summary_tool = StructuredTool.from_function(
    func=_generate_lead_summary_tool,
    name="generate_lead_summary",
    description="Generate a concise factual handoff summary from a validated lead.",
    args_schema=GenerateLeadSummaryToolInput,
)
