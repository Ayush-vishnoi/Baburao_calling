"""Validated models used by the lead qualification workflow."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator


class LeadStatus(str, Enum):
    """The lifecycle status assigned to a qualified lead."""

    NEW = "new"
    INTERESTED = "interested"
    QUALIFIED = "qualified"
    NOT_INTERESTED = "not_interested"


class LeadQualification(BaseModel):
    """Facts that can be safely handed from a conversation to a sales team.

    The model intentionally rejects unknown keys and uses strict booleans. This
    prevents a malformed model response from being treated as a valid lead.
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    project_type: Optional[str] = None
    industry: Optional[str] = None
    requirements: list[str] = Field(default_factory=list)
    existing_system: Optional[str] = None
    timeline: Optional[str] = None
    budget: Optional[str] = None
    customer_interest: StrictBool | None = None
    lead_status: LeadStatus = LeadStatus.NEW
    missing_information: list[str] = Field(default_factory=list)

    @field_validator("project_type", "industry", "existing_system", "timeline", "budget")
    @classmethod
    def blank_strings_are_unknown(cls, value: Optional[str]) -> Optional[str]:
        """Represent blank text as unknown without accepting non-strings."""

        if value is None:
            return None
        value = value.strip()
        return value or None

    @field_validator("requirements", "missing_information")
    @classmethod
    def clean_string_lists(cls, value: list[str]) -> list[str]:
        """Trim list entries and reject empty or non-string entries."""

        cleaned: list[str] = []
        for item in value:
            item = item.strip()
            if item and item not in cleaned:
                cleaned.append(item)
        return cleaned
