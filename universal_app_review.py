"""Password-only, synthetic-only reviewer sessions; never production identity tokens."""
import hashlib
import hmac
import json
import os
import secrets
from typing import Literal
from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field
from database import get_db
from trust_voice_reviewer_login import _password_spec, _review_enabled

router = APIRouter(prefix="/app-review", tags=["Universal App Review"])
EMAIL = "appreview@vfvid.com"
APPS = frozenset({"circle", "therapy", "classroom", "safety", "video", "detector", "docs", "handle"})


class Login(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=256)
    app: str


def enabled():
    return _review_enabled() and os.getenv("VERIFYD_UNIVERSAL_APP_REVIEW_ENABLED", "").strip() == "1"


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def config_digest():
    return digest(os.getenv("VERIFYD_APP_REVIEW_PASSWORD_HASH", "").strip())


def schema(cur):
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_universal_review_sessions (
        token_digest TEXT PRIMARY KEY, app TEXT NOT NULL,
        config_digest TEXT NOT NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        revoked_at TIMESTAMPTZ)""")
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_universal_review_throttle (
        id INTEGER PRIMARY KEY, window_at TIMESTAMPTZ NOT NULL, attempts INTEGER NOT NULL)""")


def reserve_attempt():
    with get_db() as conn:
        cur = conn.cursor()
        schema(cur)
        cur.execute("""INSERT INTO verifyd_universal_review_throttle VALUES (1,NOW(),1)
        ON CONFLICT(id) DO UPDATE SET
        attempts=CASE WHEN verifyd_universal_review_throttle.window_at < NOW()-INTERVAL '15 minutes'
        THEN 1 ELSE verifyd_universal_review_throttle.attempts+1 END,
        window_at=CASE WHEN verifyd_universal_review_throttle.window_at < NOW()-INTERVAL '15 minutes'
        THEN NOW() ELSE verifyd_universal_review_throttle.window_at END
        WHERE verifyd_universal_review_throttle.attempts < 20 OR
        verifyd_universal_review_throttle.window_at < NOW()-INTERVAL '15 minutes'
        RETURNING attempts""")
        if not cur.fetchone():
            raise HTTPException(429, detail="review_login_throttled")


def require_app(app):
    if app not in APPS:
        raise HTTPException(404, detail="unknown_review_application")


def require_enabled():
    if not enabled():
        raise HTTPException(404, detail="not_found")


def token_digest(authorization):
    if not authorization.startswith("Bearer "):
        raise HTTPException(401, detail="review_session_required")
    token = authorization[7:]
    if not token.startswith("vfrev1_") or len(token) != 71 or any(ch not in "0123456789abcdef" for ch in token[7:]):
        raise HTTPException(401, detail="invalid_review_session")
    return digest(token)


@router.post("/login")
def login(payload: Login):
    require_enabled()
    require_app(payload.app)
    spec = _password_spec()
    if spec is None:
        raise HTTPException(503, detail="review_login_not_configured")
    reserve_attempt()
    iterations, salt, stored = spec
    derived = hashlib.pbkdf2_hmac("sha256", payload.password.encode("utf-8"), salt, iterations, dklen=32)
    if not hmac.compare_digest(derived, stored) or payload.email.strip().lower() != EMAIL:
        raise HTTPException(401, detail="invalid_credentials")
    token = "vfrev1_" + secrets.token_hex(32)
    with get_db() as conn:
        cur = conn.cursor()
        schema(cur)
        cur.execute("""INSERT INTO verifyd_universal_review_sessions
        (token_digest,app,config_digest) VALUES (%s,%s,%s)""",
        (digest(token), payload.app, config_digest()))
    return {"ok": True, "token": token, "app": payload.app, "scope": payload.app + "_sample",
            "persistent": True, "expires_in_seconds": None}


@router.get("/{app}/session")
def session(app: str, authorization: str = Header(default="")):
    require_enabled()
    require_app(app)
    hashed = token_digest(authorization)
    with get_db() as conn:
        cur = conn.cursor()
        schema(cur)
        cur.execute("""SELECT 1 FROM verifyd_universal_review_sessions
        WHERE token_digest=%s AND app=%s AND config_digest=%s AND revoked_at IS NULL""",
        (hashed, app, config_digest()))
        if not cur.fetchone():
            raise HTTPException(401, detail="review_session_revoked")
    return {"ok": True, "app": app, "scope": app + "_sample", "persistent": True}


@router.post("/{app}/logout")
def logout(app: str, authorization: str = Header(default="")):
    require_app(app)
    hashed = token_digest(authorization)
    with get_db() as conn:
        cur = conn.cursor()
        schema(cur)
        cur.execute("""UPDATE verifyd_universal_review_sessions SET revoked_at=NOW()
        WHERE token_digest=%s AND app=%s AND revoked_at IS NULL""", (hashed, app))
    return {"ok": True}


# Reviewer-only Safety workspace. No school identity, real roster, messaging,
# media grants, push provider or production school adapter is imported here.
REVIEW_SERVICES = {
    "direct_call": "Direct Voice & Video Call",
    "announcement": "Principal's Announcement",
    "radio": "Response Radio",
    "response_room": "Live Response Room",
    "intercom": "Campus Intercom",
    "trip": "Field Trip Connect",
    "district": "District Connect",
}
REVIEW_STUDENTS = (
    {"id": "sample-1", "name": "Avery Example", "grade": "5", "handle": "@ReviewStudent1"},
    {"id": "sample-2", "name": "Jordan Example", "grade": "6", "handle": "@ReviewStudent2"},
    {"id": "sample-3", "name": "Morgan Example", "grade": "7", "handle": "@ReviewStudent3"},
)
REVIEW_EXTRA_STUDENT = {"id": "sample-4", "name": "Casey Example", "grade": "5", "handle": "@ReviewStudent4"}


class WorkspaceAction(BaseModel, extra="forbid"):
    action: Literal["raise_alert", "acknowledge_alert", "close_alert", "add_student",
                    "approve_guardian", "assign_admin", "start_communication",
                    "answer_communication", "end_communication", "mark_present",
                    "district_next", "reset"]
    target: Literal["direct_call", "announcement", "radio", "response_room", "intercom",
                    "trip", "district", "sample-1", "sample-2", "sample-3", "sample-4"] | None = None
    revision: int = Field(ge=0, le=2147483646, strict=True)


def workspace_default():
    return {"revision": 0, "alert": "active", "student_added": False,
            "guardian_approved": False, "admin_assigned": False,
            "communication": None, "answered": False,
            "attendance": [], "district_step": 0,
            "history": ["Synthetic unsafe-area report received."]}


def workspace_public(state):
    return {"ok": True, "app": "safety", "scope": "safety_sample",
            "workspace_type": "review_admin", "simulation_only": True,
            "school_name": "VeriFYD Review School",
            "students": [*REVIEW_STUDENTS, *([REVIEW_EXTRA_STUDENT] if state["student_added"] else [])],
            "services": REVIEW_SERVICES, "state": state}


def workspace_conflict():
    raise HTTPException(409, detail="review_workspace_state_changed")


def workspace_transition(state, body):
    if body.revision != state["revision"]:
        workspace_conflict()
    state = {**state, "attendance": list(state["attendance"]), "history": list(state["history"])}
    action, target = body.action, body.target
    if action not in {"start_communication", "mark_present"} and target is not None:
        raise HTTPException(422, detail="unexpected_review_target")
    if action == "reset":
        return {**workspace_default(), "revision": state["revision"] + 1}
    if action == "raise_alert" and state["alert"] in {"idle", "closed"}:
        state["alert"], event = "active", "Synthetic unsafe-area report raised."
    elif action == "acknowledge_alert" and state["alert"] == "active":
        state["alert"], event = "acknowledged", "Principal acknowledged synthetic report."
    elif action == "close_alert" and state["alert"] == "acknowledged":
        state["alert"], event = "closed", "Synthetic incident closed; no all-clear transmitted."
    elif action == "add_student" and not state["student_added"]:
        state["student_added"], event = True, "Added fictional student Casey Example."
    elif action == "approve_guardian" and not state["guardian_approved"]:
        state["guardian_approved"], event = True, "Approved fictional guardian relationship."
    elif action == "assign_admin" and not state["admin_assigned"]:
        state["admin_assigned"], event = True, "Assigned fictional backup administrator."
    elif action == "district_next" and state["district_step"] < 4 and state["communication"] != "district":
        state["district_step"] += 1
        event = ["Synthetic district application approved.", "Synthetic district representative accepted.",
                 "Synthetic principal invitation accepted and approved.", "Synthetic school link verified."][state["district_step"] - 1]
    elif action == "start_communication" and target in REVIEW_SERVICES and state["communication"] is None:
        if target == "district" and state["district_step"] != 4:
            workspace_conflict()
        state["communication"] = target
        state["answered"] = target not in {"direct_call", "district"}
        if target == "trip":
            state["attendance"] = []
        event = "Simulated " + REVIEW_SERVICES[target] + " started."
    elif action == "answer_communication" and state["communication"] in {"direct_call", "district"} and not state["answered"]:
        state["answered"], event = True, "Simulated recipient answered the call."
    elif action == "end_communication" and state["communication"] is not None:
        event = "Simulated " + REVIEW_SERVICES[state["communication"]] + " ended."
        state["communication"], state["answered"] = None, False
    elif action == "mark_present" and state["communication"] == "trip":
        eligible = {student["id"] for student in REVIEW_STUDENTS}
        if state["student_added"]:
            eligible.add(REVIEW_EXTRA_STUDENT["id"])
        if target not in eligible or target in state["attendance"]:
            workspace_conflict()
        state["attendance"].append(target)
        event = "Synthetic attendance recorded."
    else:
        workspace_conflict()
    state["revision"] += 1
    state["history"] = [event, *state["history"]][:16]
    return state


def workspace_session(cur, hashed):
    # Serialize against logout and concurrent workspace edits. The app and
    # current password configuration must match; never create a real identity.
    cur.execute("""SELECT 1 FROM verifyd_universal_review_sessions
        WHERE token_digest=%s AND app=%s AND config_digest=%s AND revoked_at IS NULL
        FOR UPDATE""", (hashed, "safety", config_digest()))
    if not cur.fetchone():
        raise HTTPException(401, detail="review_session_revoked")


def workspace_schema(cur):
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_review_workspace (
        token_digest TEXT PRIMARY KEY REFERENCES verifyd_universal_review_sessions(token_digest) ON DELETE CASCADE,
        state JSONB NOT NULL)""")


def load_workspace(cur, hashed):
    cur.execute("SELECT state FROM verifyd_safety_review_workspace WHERE token_digest=%s", (hashed,))
    row = cur.fetchone()
    return row["state"] if row else workspace_default()


@router.get("/safety/workspace")
def safety_workspace(authorization: str = Header(default="")):
    require_enabled()
    hashed = token_digest(authorization)
    with get_db() as conn:
        cur = conn.cursor()
        schema(cur)
        workspace_session(cur, hashed)
        workspace_schema(cur)
        return workspace_public(load_workspace(cur, hashed))


@router.post("/safety/workspace/actions")
def safety_workspace_action(body: WorkspaceAction, authorization: str = Header(default="")):
    require_enabled()
    hashed = token_digest(authorization)
    with get_db() as conn:
        cur = conn.cursor()
        schema(cur)
        workspace_session(cur, hashed)
        workspace_schema(cur)
        state = workspace_transition(load_workspace(cur, hashed), body)
        cur.execute("""INSERT INTO verifyd_safety_review_workspace(token_digest,state)
            VALUES(%s,%s::jsonb) ON CONFLICT(token_digest) DO UPDATE SET state=EXCLUDED.state""",
            (hashed, json.dumps(state)))
        return workspace_public(state)
