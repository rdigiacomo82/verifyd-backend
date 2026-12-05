"""Persistent school communications session policy, independent of media connections.

Foundation only: no routes, media grants, push delivery or production activation.
"""
from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, Field, model_validator

Mode = Literal["announcement", "radio", "response_room"]
Channel = Literal["school", "emergency"]
Audience = Literal["administrators", "response", "staff", "students", "guardians", "everyone"]

FEATURE_FLAGS = {
    "announcement": "VERIFYD_SAFETY_ANNOUNCEMENTS_ENABLED",
    "radio": "VERIFYD_SAFETY_RESPONSE_RADIO_ENABLED",
    "response_room": "VERIFYD_SAFETY_RESPONSE_ROOMS_ENABLED",
}
AUDIENCES = {
    "administrators": frozenset({"admin"}),
    "response": frozenset({"admin", "response"}),
    "staff": frozenset({"admin", "response", "staff"}),
    "students": frozenset({"admin", "response", "staff", "student"}),
    "guardians": frozenset({"guardian"}),
    "everyone": frozenset({"admin", "response", "staff", "student", "guardian"}),
}


def _flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def enabled(school_id: str, mode: Mode) -> bool:
    schools = {v.strip() for v in os.getenv("VERIFYD_SAFETY_LIVE_COMMS_SCHOOL_IDS", "").split(",") if v.strip()}
    return bool(school_id and school_id in schools
                and _flag("VERIFYD_SAFETY_LIVE_COMMS_ENABLED")
                and _flag(FEATURE_FLAGS[mode]))


class SessionRequest(BaseModel):
    mode: Mode
    channel: Channel
    audience: Audience = "response"
    incident_id: str | None = Field(default=None, min_length=1, max_length=128)
    written_instruction: str = Field(default="", max_length=1500)
    client_id: str = Field(min_length=12, max_length=100)

    @model_validator(mode="after")
    def validate_scope(self):
        if self.channel == "emergency" and not self.incident_id:
            raise ValueError("emergency session requires an incident")
        if self.channel == "school" and self.incident_id is not None:
            raise ValueError("routine channel cannot reference an emergency")
        if self.mode != "announcement" and self.audience not in {"administrators", "response"}:
            raise ValueError("interactive media is restricted to response personnel")
        if self.mode == "announcement" and not self.written_instruction.strip():
            raise ValueError("written instructions are required")
        return self


def can_start(role: str, request: SessionRequest) -> bool:
    # Caller must derive role from current authenticated school membership.
    # Principal-only announcements are checked separately by the adapter.
    return role == "admin" or (
        role == "response" and request.mode != "announcement"
        and request.audience == "response"
    )


def can_join(role: str, request: SessionRequest) -> bool:
    return role in AUDIENCES[request.audience]


def media_permissions(role: str, request: SessionRequest, *, is_creator: bool) -> dict:
    """Maximum initial media permissions; never grants a radio speaking floor.

    The future transport adapter must also verify session membership and
    current authorization, and enforce revocation at the media server.
    """
    eligible = can_join(role, request) or (is_creator and can_start(role, request))
    if not eligible:
        return {"subscribe": False, "microphone": False, "camera": False}
    if request.mode == "announcement":
        return {"subscribe": True, "microphone": is_creator and role == "admin", "camera": False}
    if request.mode == "radio":
        return {"subscribe": True, "microphone": False, "camera": False}
    return {"subscribe": True, "microphone": role in {"admin", "response"}, "camera": role in {"admin", "response"}}


def can_close(role: str) -> bool:
    return role == "admin"
