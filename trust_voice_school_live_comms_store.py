"""Persistent logical communication sessions; no automatic expiry.

Internal storage only. Callers must authenticate and authorize all actions,
validate incident ownership, and enforce live activation before invoking writes.
No media tokens, push delivery or public routes are provided here.
"""
import uuid

from database import get_db
from trust_voice_school_live_comms_policy import SessionRequest

DDL = (
    """CREATE TABLE IF NOT EXISTS verifyd_safety_live_comms_sessions (
        session_id TEXT PRIMARY KEY,
        school_id TEXT NOT NULL REFERENCES verifyd_safety_training_schools(school_id),
        creator_id TEXT NOT NULL REFERENCES verifyd_identities(id),
        client_id TEXT NOT NULL,
        mode TEXT NOT NULL CHECK(mode IN ('announcement','radio','response_room')),
        channel TEXT NOT NULL CHECK(channel IN ('school','emergency')),
        incident_id TEXT,
        audience TEXT NOT NULL CHECK(audience IN ('administrators','response','staff','students','guardians','everyone')),
        written_instruction TEXT NOT NULL DEFAULT '',
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        closed_at TIMESTAMPTZ,
        closed_by TEXT REFERENCES verifyd_identities(id),
        CHECK((channel='emergency' AND incident_id IS NOT NULL)
            OR (channel='school' AND incident_id IS NULL)),
        CHECK((closed_at IS NULL)=(closed_by IS NULL)),
        UNIQUE(school_id,creator_id,client_id),
        UNIQUE(school_id,session_id)
    )""",
    """CREATE TABLE IF NOT EXISTS verifyd_safety_live_comms_members (
        school_id TEXT NOT NULL,
        session_id TEXT NOT NULL,
        identity_id TEXT NOT NULL REFERENCES verifyd_identities(id),
        invited_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        acknowledged_at TIMESTAMPTZ,
        revoked_at TIMESTAMPTZ,
        PRIMARY KEY(session_id,identity_id),
        FOREIGN KEY(school_id,session_id)
          REFERENCES verifyd_safety_live_comms_sessions(school_id,session_id)
    )""",
    """CREATE INDEX IF NOT EXISTS verifyd_safety_live_comms_open
        ON verifyd_safety_live_comms_sessions(school_id,channel)
        WHERE closed_at IS NULL""",
)


def ensure_schema():
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("SELECT pg_advisory_xact_lock(hashtext('verifyd_safety_live_comms_v1'))")
        for statement in DDL:
            cur.execute(statement)


def create_session(cur, school_id: str, creator_id: str,
                   request: SessionRequest, recipient_ids: list[str]):
    """Use a caller-owned transaction; retrying the same request cannot reopen a session."""
    sid = "scomms_" + uuid.uuid4().hex
    cur.execute("""INSERT INTO verifyd_safety_live_comms_sessions
        (session_id,school_id,creator_id,client_id,mode,channel,incident_id,audience,written_instruction)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
        ON CONFLICT(school_id,creator_id,client_id) DO NOTHING
        RETURNING *""",
        (sid,school_id,creator_id,request.client_id,request.mode,request.channel,
         request.incident_id,request.audience,request.written_instruction))
    row = cur.fetchone()
    if row is None:
        cur.execute("""SELECT * FROM verifyd_safety_live_comms_sessions
            WHERE school_id=%s AND creator_id=%s AND client_id=%s""",
            (school_id,creator_id,request.client_id))
        row = cur.fetchone()
        if any(row[k] != getattr(request,k) for k in
               ("mode","channel","incident_id","audience","written_instruction")):
            raise ValueError("client_id already used for a different request")
        return dict(row), False
    for identity_id in sorted(set(recipient_ids) | {creator_id}):
        cur.execute("""INSERT INTO verifyd_safety_live_comms_members
            (school_id,session_id,identity_id) VALUES (%s,%s,%s)""",
            (school_id,sid,identity_id))
    return dict(row), True


def open_sessions_for(cur, school_id: str, identity_id: str):
    """Membership snapshot only; caller must revalidate current school roles."""
    cur.execute("""SELECT s.* FROM verifyd_safety_live_comms_sessions s
        JOIN verifyd_safety_live_comms_members m
          ON m.school_id=s.school_id AND m.session_id=s.session_id
        WHERE s.school_id=%s AND m.identity_id=%s AND m.revoked_at IS NULL
          AND s.closed_at IS NULL ORDER BY s.created_at DESC""",
        (school_id,identity_id))
    return [dict(row) for row in cur.fetchall()]


def close_session(cur, school_id: str, session_id: str, authorized_admin_id: str):
    """Only invoke after current administrator authorization. Idempotent closure."""
    cur.execute("""UPDATE verifyd_safety_live_comms_sessions
        SET closed_at=NOW(),closed_by=%s
        WHERE school_id=%s AND session_id=%s AND closed_at IS NULL
        RETURNING session_id""", (authorized_admin_id,school_id,session_id))
    return cur.fetchone() is not None
