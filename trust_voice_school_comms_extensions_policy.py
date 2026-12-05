"""Extension scope policies for future Safety communications adapters.

Pure policy foundation only. All facts must be derived from verified server-side
records; never instantiate context directly from an untrusted request. No routes,
database changes, device activation, media tokens or notifications.
"""
from dataclasses import dataclass
from datetime import datetime
from typing import Literal
import os

Extension = Literal["campus_intercom", "field_trip_connect", "district_connect"]
FLAGS = {
    "campus_intercom": "VERIFYD_SAFETY_CAMPUS_INTERCOM_ENABLED",
    "field_trip_connect": "VERIFYD_SAFETY_FIELD_TRIP_CONNECT_ENABLED",
    "district_connect": "VERIFYD_SAFETY_DISTRICT_CONNECT_ENABLED",
}


def enabled(school_id: str, extension: Extension) -> bool:
    def flag(name):
        return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}
    schools = {s.strip() for s in os.getenv("VERIFYD_SAFETY_LIVE_COMMS_SCHOOL_IDS", "").split(",") if s.strip()}
    return bool(school_id and school_id in schools
                and flag("VERIFYD_SAFETY_LIVE_COMMS_ENABLED")
                and flag(FLAGS[extension]))


@dataclass(frozen=True)
class IntercomScope:
    school_id: str
    endpoint_school_id: str
    actor_role: str
    actor_current: bool
    endpoint_approved: bool
    endpoint_assignment_current: bool


def can_contact_endpoint(scope: IntercomScope) -> bool:
    return bool(scope.school_id and scope.school_id == scope.endpoint_school_id
                and scope.actor_current and scope.actor_role == "admin"
                and scope.endpoint_approved and scope.endpoint_assignment_current)


@dataclass(frozen=True)
class TripScope:
    school_id: str
    trip_school_id: str
    trip_id: str
    membership_trip_id: str
    actor_role: str
    identity_verified: bool
    trip_approved: bool
    trip_closed: bool
    membership_accepted: bool
    membership_revoked: bool
    membership_expires_at: datetime


def can_join_trip(scope: TripScope, now: datetime) -> bool:
    if now.tzinfo is None or scope.membership_expires_at.tzinfo is None:
        return False
    return bool(scope.school_id and scope.school_id == scope.trip_school_id
                and scope.trip_id and scope.trip_id == scope.membership_trip_id
                and scope.actor_role in {"admin", "teacher", "chaperone"}
                and scope.identity_verified and scope.trip_approved and not scope.trip_closed
                and scope.membership_accepted and not scope.membership_revoked
                and now < scope.membership_expires_at)


@dataclass(frozen=True)
class DistrictScope:
    school_id: str
    agreement_school_id: str
    incident_school_id: str
    district_id: str
    agreement_district_id: str
    incident_id: str
    invitation_incident_id: str
    identity_verified: bool
    district_authority_verified: bool
    agreement_current: bool
    invitation_accepted: bool
    invitation_revoked: bool
    incident_open: bool
    invitation_expires_at: datetime
    granted_actions: frozenset[str]


def can_join_district_incident(scope: DistrictScope, action: str, now: datetime) -> bool:
    if now.tzinfo is None or scope.invitation_expires_at.tzinfo is None:
        return False
    return bool(scope.school_id and scope.school_id == scope.agreement_school_id == scope.incident_school_id
                and scope.district_id and scope.district_id == scope.agreement_district_id
                and scope.incident_id and scope.incident_id == scope.invitation_incident_id
                and scope.identity_verified and scope.district_authority_verified
                and scope.agreement_current and scope.invitation_accepted
                and not scope.invitation_revoked and scope.incident_open
                and now < scope.invitation_expires_at
                and action in {"voice", "video", "radio", "incident_update"}
                and action in scope.granted_actions)
