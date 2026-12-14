"""Default-off logical session API. No media or push until transport is validated."""
from typing import Optional
from fastapi import APIRouter, Header, HTTPException
from database import get_db
from trust_voice_school_safety_training import _actor, _live_rollout_allowed
from trust_voice_school_broadcasts import schema, role, gate, ROLE_SQL, POLICY_VERSION
from trust_voice_school_live_comms_policy import (
    SessionRequest, FEATURE_FLAGS, AUDIENCES, enabled, can_start, can_join, can_close,
)
from trust_voice_school_live_comms_store import (
    ensure_schema, create_session, open_sessions_for, close_session,
)

from trust_voice_school_call_invites import router as school_calls_router

router = APIRouter(prefix="/trust-voice/school-safety", tags=["School communications sessions"])


def fail(status, code):
    raise HTTPException(status, detail={"error": code})


def prepare(school_id, authorization):
    if not any(enabled(school_id, mode) for mode in FEATURE_FLAGS):
        fail(404, "not_found")
    actor = _actor(authorization)
    schema()
    ensure_schema()
    return str(actor["id"])


def authorized(cur, school_id, aid):
    kind, principal = role(cur, school_id, aid)
    if not gate(cur, school_id) or not _live_rollout_allowed(school_id):
        fail(403, "live_school_authorization_required")
    cur.execute("SELECT active FROM verifyd_safety_live_school_activation WHERE school_id=%s", (school_id,))
    activation = cur.fetchone()
    if not activation or not activation["active"]:
        fail(403, "live_school_authorization_required")
    return kind, principal


def public(row):
    return {k: row[k] for k in ("session_id", "mode", "channel", "incident_id",
        "audience", "written_instruction", "created_at", "closed_at")}


@router.get("/schools/{school_id}/live-comms/sessions")
def list_sessions(school_id: str, authorization: Optional[str] = Header(default=None)):
    aid = prepare(school_id, authorization)
    with get_db() as conn:
        cur = conn.cursor()
        kind, principal = authorized(cur, school_id, aid)
        sessions = []
        for row in open_sessions_for(cur, school_id, aid):
            req = SessionRequest(**row)
            if enabled(school_id, req.mode) and (can_join(kind, req) or
                    (row["creator_id"] == aid and can_start(kind, req))):
                sessions.append(public(row))
    return {"ok": True, "sessions": sessions, "media_available": False,
            "notifications_available": False}


@router.post("/schools/{school_id}/live-comms/sessions")
def start_session(school_id: str, payload: SessionRequest,
                  authorization: Optional[str] = Header(default=None)):
    aid = prepare(school_id, authorization)
    if not enabled(school_id, payload.mode):
        fail(404, "not_found")
    # Pilot scope: authenticated adult staff only. Student device sessions,
    # guardians and cross-district invitations need separate reviewed adapters.
    if payload.audience not in {"administrators", "response", "staff"}:
        fail(403, "adult_staff_pilot_only")
    with get_db() as conn:
        cur = conn.cursor()
        kind, principal = authorized(cur, school_id, aid)
        if not can_start(kind, payload) or (payload.mode == "announcement" and not principal):
            fail(403, "communications_start_forbidden")
        if payload.channel == "emergency":
            # The incident reference in this pilot is an active school broadcast ID.
            cur.execute("""SELECT alert_id FROM verifyd_safety_broadcasts
                WHERE school_id=%s AND alert_id=%s AND closed_at IS NULL
                AND category<>'all_clear' FOR UPDATE""", (school_id, payload.incident_id))
            if not cur.fetchone():
                fail(409, "active_school_broadcast_required")
        cur.execute("SELECT identity_id FROM (" + ROLE_SQL + ") q WHERE kind=ANY(%s)",
                    (POLICY_VERSION, POLICY_VERSION, school_id, sorted(AUDIENCES[payload.audience])))
        recipients = [str(r["identity_id"]) for r in cur.fetchall()]
        try:
            row, created = create_session(cur, school_id, aid, payload, recipients)
        except ValueError:
            fail(409, "client_id_conflict")
    return {"ok": True, "session": public(row), "created": created,
            "media_available": False, "notifications_sent": False}


@router.post("/schools/{school_id}/live-comms/sessions/{session_id}/close")
def end_session(school_id: str, session_id: str, authorization: Optional[str] = Header(default=None)):
    aid = prepare(school_id, authorization)
    with get_db() as conn:
        cur = conn.cursor()
        kind, _ = authorized(cur, school_id, aid)
        if not can_close(kind):
            fail(403, "communications_close_forbidden")
        cur.execute("SELECT mode FROM verifyd_safety_live_comms_sessions WHERE school_id=%s AND session_id=%s",
                    (school_id, session_id))
        row = cur.fetchone()
        if not row or not enabled(school_id, row["mode"]):
            fail(404, "not_found")
        changed = close_session(cur, school_id, session_id, aid)
    return {"ok": True, "closed": True, "changed": changed, "incident_closed": False}

import trust_voice_school_call_delivery  # Registers call-device routes before mounting.
router.include_router(school_calls_router)
from trust_voice_school_call_network import router as school_network_router
router.include_router(school_network_router)
from trust_voice_school_call_groups import router as school_groups_router
router.include_router(school_groups_router)

# Separately gated synthetic Test School media pilot; does not enable live emergency delivery.
from trust_voice_school_test_live_media import router as test_live_media_router
router.include_router(test_live_media_router)
from trust_voice_school_native_media import router as native_school_media_router
router.include_router(native_school_media_router)
