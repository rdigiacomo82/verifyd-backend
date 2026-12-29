"""Optional native alerts for already released, private Therapy calendar notices.

The in-app inbox is the durable source of work. A separate worker tracks each
subscription independently. No provider work runs inside a calendar transaction.
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
import threading
import time
from datetime import timedelta
from typing import Literal, Optional
from uuid import UUID, uuid4

import httpx
from fastapi import APIRouter, Header, HTTPException, Query
from pydantic import BaseModel, Field, StrictBool

from database import get_db

router = APIRouter(prefix="/trust-voice/therapy/calendar-native", tags=["Therapy calendar"])
log = logging.getLogger(__name__)
BUNDLE = "com.verifyd.therapy"
BODIES = {
    "appointment": "You have an appointment reminder. Open Therapy to view it.",
    "assignment": "An assignment is ready. Open Therapy to view it.",
}
FLAG = "VERIFYD_THERAPY_CALENDAR_NATIVE_PUSH_ENABLED"
_LOCK = threading.Lock()
_READY = False


def enabled():
    import verifyd_therapy_calendar as calendar

    return calendar.enabled() and os.getenv(FLAG, "").strip().lower() in {"1", "true", "yes", "on"}


def schema():
    import verifyd_therapy_calendar as calendar

    global _READY
    if _READY:
        return
    calendar.schema()
    with _LOCK:
        if _READY:
            return
        with get_db() as conn:
            cur = conn.cursor()
            cur.execute("SELECT pg_advisory_xact_lock(hashtext('therapy_calendar_native_v1'))")
            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_therapy_calendar_bindings(
                installation UUID PRIMARY KEY,
                generation BIGINT NOT NULL,
                session_id TEXT NOT NULL,
                identity_id TEXT NOT NULL REFERENCES verifyd_identities(id) ON DELETE CASCADE,
                subscription_id UUID UNIQUE, transport TEXT, digest TEXT, ciphertext TEXT,
                bound_at TIMESTAMPTZ, UNIQUE(transport,digest))""")
            cur.execute("""CREATE INDEX IF NOT EXISTS idx_therapy_calendar_bindings_recipient
                ON verifyd_therapy_calendar_bindings(identity_id) WHERE subscription_id IS NOT NULL""")
            cur.execute("""CREATE INDEX IF NOT EXISTS idx_therapy_calendar_created
                ON verifyd_therapy_calendar_notices(created_at) WHERE read_at IS NULL""")
            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_therapy_calendar_deliveries(
                notice_id TEXT REFERENCES verifyd_therapy_calendar_notices(notice_id) ON DELETE CASCADE,
                subscription_id UUID, state TEXT NOT NULL DEFAULT 'pending',
                attempts INTEGER NOT NULL DEFAULT 0, next_attempt TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                claimed_at TIMESTAMPTZ, PRIMARY KEY(notice_id,subscription_id))""")
            cur.execute("""CREATE INDEX IF NOT EXISTS idx_therapy_calendar_next_push
                ON verifyd_therapy_calendar_deliveries(next_attempt) WHERE state='pending'""")
            cur.execute("""CREATE INDEX IF NOT EXISTS idx_therapy_calendar_claimed
                ON verifyd_therapy_calendar_deliveries(claimed_at) WHERE state='claimed'""")
        _READY = True


class Registration(BaseModel, extra="forbid"):
    installation: UUID
    transport: Literal["fcm", "apns-production", "apns-sandbox"]
    app_id: Literal["com.verifyd.therapy"]
    token: str = Field(min_length=32, max_length=4096, repr=False)
    opted_in: StrictBool
    generation: int = Field(ge=1, le=9007199254740991, strict=True)


def _identity(authorization):
    from trust_voice_native_calls import _auth

    who, session = _auth(authorization, require_pilot=False)
    if (who.get("status") != "active" or session.get("purpose") != "trust_voice_session"
            or not session.get("session_id")):
        raise HTTPException(401, "Persistent Therapy session required")
    return str(who["id"]), str(session["session_id"])


def _token(transport, token):
    if transport == "fcm":
        if re.fullmatch(r"[A-Za-z0-9_:.-]{32,4096}", token):
            return token
    elif re.fullmatch(r"(?:[0-9a-fA-F]{2}){16,128}", token):
        return token.lower()
    raise HTTPException(422, "Invalid calendar device token")


def _lock(cur, uid, sid, installation, generation, token_key=None):
    keys = ["identity:" + uid, "install:" + installation]
    if token_key:
        keys.append("token:" + token_key)
    for key in sorted(keys):
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", ("therapy-calendar:" + key,))
    cur.execute("""SELECT 1 FROM verifyd_voice_sessions s JOIN verifyd_identities i ON i.id=s.identity_id
        WHERE s.session_id=%s AND s.identity_id=%s AND s.revoked_at IS NULL AND i.status='active'""",
        (sid, uid))
    if not cur.fetchone():
        raise HTTPException(401, "Session no longer active")
    cur.execute("""SELECT * FROM verifyd_therapy_calendar_bindings
        WHERE installation=%s FOR UPDATE""", (installation,))
    row = cur.fetchone()
    if row and generation < row["generation"]:
        raise HTTPException(409, "Calendar operation superseded")
    return row


# Leave a generation tombstone when a device opts out, moves or is rejected.
_CLEAR = """UPDATE verifyd_therapy_calendar_bindings SET subscription_id=NULL,
    transport=NULL,digest=NULL,ciphertext=NULL,bound_at=NULL"""


@router.put("/devices")
def register(body: Registration, authorization: Optional[str] = Header(None)):
    if not enabled():
        raise HTTPException(404, "Therapy calendar native notifications unavailable")
    if not body.opted_in:
        raise HTTPException(422, "Explicit consent required")
    uid, sid = _identity(authorization)
    from trust_voice_native_calls import _token_cipher
    if body.transport == "fcm":
        from trust_voice_android_calls import configured
    else:
        from trust_voice_native_calls import configured
    if not configured():
        raise HTTPException(503, "Therapy calendar provider unavailable")
    token = _token(body.transport, body.token)
    digest = hashlib.sha256(token.encode()).hexdigest()
    ciphertext = _token_cipher().encrypt(token.encode()).decode()
    install = str(body.installation)
    schema()
    with get_db() as conn:
        cur = conn.cursor()
        row = _lock(cur, uid, sid, install, body.generation, body.transport + ":" + digest)
        same = (row and row["identity_id"] == uid and row["session_id"] == sid
                and row["digest"] == digest and row["transport"] == body.transport)
        if row and body.generation == row["generation"] and not same:
            raise HTTPException(409, "Calendar operation superseded")
        cur.execute("""SELECT count(*) AS n FROM verifyd_therapy_calendar_bindings d
            JOIN verifyd_voice_sessions s USING(identity_id,session_id)
            WHERE d.identity_id=%s AND s.revoked_at IS NULL AND d.subscription_id IS NOT NULL
              AND d.installation<>%s AND NOT(d.transport=%s AND d.digest=%s)""",
            (uid, install, body.transport, digest))
        if cur.fetchone()["n"] >= 8:
            raise HTTPException(409, "Device limit")
        cur.execute(_CLEAR + " WHERE transport=%s AND digest=%s AND installation<>%s",
                    (body.transport, digest, install))
        subscription = str(row["subscription_id"]) if same else str(uuid4())
        cur.execute("""INSERT INTO verifyd_therapy_calendar_bindings AS b
            (installation,generation,identity_id,session_id,subscription_id,transport,digest,ciphertext,bound_at)
            VALUES(%s,%s,%s,%s,%s,%s,%s,%s,clock_timestamp())
            ON CONFLICT(installation) DO UPDATE SET generation=EXCLUDED.generation,
            identity_id=EXCLUDED.identity_id, session_id=EXCLUDED.session_id,
            subscription_id=EXCLUDED.subscription_id, transport=EXCLUDED.transport,
            digest=EXCLUDED.digest,ciphertext=EXCLUDED.ciphertext,
            bound_at=CASE WHEN b.subscription_id=EXCLUDED.subscription_id THEN b.bound_at
                          ELSE EXCLUDED.bound_at END""",
            (install, body.generation, uid, sid, subscription, body.transport, digest, ciphertext))
    return {"registered": True, "identity_id": uid, "app_id": BUNDLE, "subscription_id": subscription}


@router.delete("/devices/{installation}")
def unregister(installation: UUID, generation: int = Query(ge=1, le=9007199254740991),
               authorization: Optional[str] = Header(None)):
    # Opt-out remains available when delivery is disabled, even before the
    # first PUT arrives. Only the bound session can disconnect a live device.
    uid, sid = _identity(authorization)
    install = str(installation)
    schema()
    with get_db() as conn:
        cur = conn.cursor()
        row = _lock(cur, uid, sid, install, generation)
        if row:
            if row["session_id"] != sid or row["identity_id"] != uid:
                raise HTTPException(409, "Calendar operation superseded")
            cur.execute(_CLEAR + ",generation=%s WHERE installation=%s", (generation, install))
        else:
            cur.execute("""INSERT INTO verifyd_therapy_calendar_bindings
                (installation,generation,identity_id,session_id) VALUES(%s,%s,%s,%s)""",
                (install, generation, uid, sid))
    return {"registered": False}


def _reconcile():
    with get_db() as conn:
        cur = conn.cursor()
        # A process crash after provider acceptance cannot be distinguished
        # from a crash before the response. Never replay an ambiguous attempt.
        cur.execute("""UPDATE verifyd_therapy_calendar_deliveries SET state='uncertain'
            WHERE state='claimed' AND claimed_at<NOW()-INTERVAL '2 minutes'""")
        cur.execute("""INSERT INTO verifyd_therapy_calendar_deliveries(notice_id,subscription_id)
            SELECT n.notice_id,d.subscription_id FROM verifyd_therapy_calendar_notices n
            JOIN verifyd_therapy_calendar_jobs j USING(job_id)
            JOIN verifyd_therapy_calendar_bindings d ON d.identity_id=n.recipient_id
            JOIN verifyd_voice_sessions s ON s.identity_id=d.identity_id AND s.session_id=d.session_id
            WHERE n.created_at>NOW()-INTERVAL '10 minutes' AND n.read_at IS NULL
              AND j.state='released' AND s.revoked_at IS NULL AND d.subscription_id IS NOT NULL
              AND d.bound_at<=n.created_at
            ORDER BY n.notice_id,d.subscription_id ON CONFLICT DO NOTHING""")


def _claim():
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""WITH candidate AS (
            SELECT notice_id,subscription_id FROM verifyd_therapy_calendar_deliveries
            WHERE state='pending' AND next_attempt<=NOW()
            ORDER BY next_attempt LIMIT 1 FOR UPDATE SKIP LOCKED)
            UPDATE verifyd_therapy_calendar_deliveries q
            SET state='claimed',claimed_at=NOW(),attempts=attempts+1
            FROM candidate c WHERE q.notice_id=c.notice_id AND q.subscription_id=c.subscription_id
            RETURNING q.notice_id,q.subscription_id,q.attempts,
              (SELECT transport FROM verifyd_therapy_calendar_bindings d
               WHERE d.subscription_id=q.subscription_id) AS transport""")
        return cur.fetchone()


def _eligible(claim):
    # Re-evaluate after provider authorization and on every retry. Never copy
    # a title, account, program, exercise, appointment time or URL to a push.
    if not enabled():
        return None
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""SELECT j.kind,j.start_at,j.owner_id,j.program_id,j.task_id,
                n.created_at,n.recipient_id,d.ciphertext
            FROM verifyd_therapy_calendar_notices n JOIN verifyd_therapy_calendar_jobs j USING(job_id)
            JOIN verifyd_therapy_calendar_deliveries q USING(notice_id)
            JOIN verifyd_therapy_calendar_bindings d ON d.subscription_id=q.subscription_id
            JOIN verifyd_voice_sessions s ON s.session_id=d.session_id AND s.identity_id=d.identity_id
            JOIN verifyd_identities i ON i.id=n.recipient_id AND i.status='active'
            JOIN verifyd_identities o ON o.id=j.owner_id AND o.status='active'
            WHERE n.notice_id=%s AND q.subscription_id=%s AND q.state='claimed'
              AND q.attempts=%s AND d.transport=%s AND d.identity_id=n.recipient_id
              AND d.bound_at<=n.created_at AND s.revoked_at IS NULL AND n.read_at IS NULL
              AND n.created_at>NOW()-INTERVAL '10 minutes' AND j.state='released'""",
            (claim["notice_id"], str(claim["subscription_id"]), claim["attempts"], claim["transport"]))
        row = cur.fetchone()
        if not row:
            return None
        expires = row["created_at"] + timedelta(minutes=10)
        uid = row["recipient_id"]
        if row["kind"] == "appointment":
            if row["owner_id"] != uid:
                return None
            expires = min(expires, row["start_at"] + timedelta(minutes=15))
        else:
            from trust_voice_therapy_practice import enabled as practice_enabled, _membership, _visible_task

            if not practice_enabled():
                return None
            try:
                member = _membership(cur, row["program_id"], uid)
                if member["professional_id"] != row["owner_id"]:
                    return None
                task = _visible_task(cur, row["program_id"], row["task_id"], uid)
            except HTTPException as exc:
                if exc.status_code < 500:
                    return None
                raise
            if task["due_at"]:
                expires = min(expires, task["due_at"])
        return row["kind"], row["ciphertext"], int(expires.timestamp())


def _finish(claim, state, delay=0):
    if state == "pending" and (claim["attempts"] >= 3 or delay >= 600):
        state = "failed"
    with get_db() as conn:
        cur = conn.cursor()
        if state == "invalid":
            cur.execute(_CLEAR + " WHERE subscription_id=%s", (str(claim["subscription_id"]),))
            state = "failed"
        cur.execute("""UPDATE verifyd_therapy_calendar_deliveries SET state=%s,
            next_attempt=NOW()+(%s * INTERVAL '1 second')
            WHERE notice_id=%s AND subscription_id=%s AND state='claimed' AND attempts=%s""",
            (state, min(delay, 600), claim["notice_id"], str(claim["subscription_id"]), claim["attempts"]))


def _post(url, headers, body):
    # A direct transport avoids httpx.Client's INFO log of the full APNs
    # device URL. Never follow redirects with a provider bearer credential.
    timeout = httpx.Timeout(4.0).as_dict()
    request = httpx.Request("POST", url, headers=headers, json=body, extensions={"timeout": timeout})
    with httpx.HTTPTransport(http2=True, retries=0) as transport:
        response = transport.handle_request(request)
        try:
            response.read()
            return response
        finally:
            response.close()


def _dispatch(claim, credentials):
    from trust_voice_native_calls import _token_cipher

    channel = claim["transport"]
    if channel not in {"fcm", "apns-production", "apns-sandbox"} or not enabled():
        return "revoked", 0
    android = channel == "fcm"
    backoff = 15 * 2 ** (claim["attempts"] - 1)
    if channel not in credentials:
        if android:
            from trust_voice_android_calls import _access_token
            credentials[channel] = "Bearer " + _access_token()
        else:
            from trust_voice_native_calls import _provider_token
            credentials[channel] = "bearer " + _provider_token()
    ready = _eligible(claim)
    if not ready:
        return "revoked", 0
    kind, ciphertext, expires = ready
    ttl = expires - int(time.time())
    if ttl <= 0:
        return "revoked", 0
    token = _token(channel, _token_cipher().decrypt(ciphertext.encode()).decode())
    key = hashlib.sha256(claim["notice_id"].encode()).hexdigest()
    data = {"type": "therapy_calendar_notice", "notice": kind, "key": key,
            "expires_at": str(expires), "subscription_id": str(claim["subscription_id"])}
    headers = {"authorization": credentials[channel]}
    if android:
        project = os.environ["VERIFYD_ANDROID_FIREBASE_PROJECT_ID"]
        url = f"https://fcm.googleapis.com/v1/projects/{project}/messages:send"
        # Data-only: the app checks current opt-in, binding and age before display.
        body = {"message": {"token": token, "data": data,
                "android": {"priority": "HIGH", "ttl": f"{min(ttl,600)}s",
                            "restricted_package_name": BUNDLE}}}
    else:
        host = "api.sandbox.push.apple.com" if channel == "apns-sandbox" else "api.push.apple.com"
        url = f"https://{host}/3/device/{token}"
        headers.update({"apns-push-type": "alert", "apns-topic": BUNDLE,
                        "apns-expiration": str(expires), "apns-collapse-id": key})
        body = {**data, "aps": {"alert": {"title": "VeriFYD Therapy", "body": BODIES[kind]},
                                "sound": "default", "interruption-level": "active"}}
    try:
        response = _post(url, headers, body)
    except (httpx.ConnectError, httpx.ConnectTimeout):
        return "pending", backoff
    except Exception:
        # The request may have reached the gateway. Preserve the inbox and
        # avoid duplicate alerts if a write or response was interrupted.
        return "uncertain", 0
    if response.is_success:
        return "accepted", 0
    if android:
        from trust_voice_android_calls import _fcm_error_code
        if _fcm_error_code(response) == "UNREGISTERED":
            return "invalid", 0
    elif response.status_code == 410:
        return "invalid", 0
    if response.status_code in {429, 500, 502, 503, 504}:
        retry = response.headers.get("retry-after", "0")
        if not re.fullmatch(r"[0-9]{1,6}", retry):
            return "failed", 0
        return "pending", max(int(retry), 60 if response.status_code == 429 else 0, backoff)
    return "failed", 0


def tick(limit=32):
    if not enabled():
        return
    schema()
    _reconcile()
    credentials = {}
    for _ in range(limit):
        claim = _claim()
        if not claim:
            break
        try:
            state, delay = _dispatch(claim, credentials)
        except Exception as exc:
            log.warning("Therapy calendar native provider unavailable (%s)", type(exc).__name__)
            state, delay = "pending", 15 * 2 ** (claim["attempts"] - 1)
        _finish(claim, state, delay)


def statuses(cur, rows):
    if not rows or not _READY or not enabled():
        return
    # Optional telemetry must never interfere with private inbox access.
    cur.execute("SAVEPOINT therapy_calendar_native_status")
    try:
        cur.execute("""SELECT notice_id, CASE
            WHEN bool_or(state='accepted') THEN 'accepted'
            WHEN bool_or(state IN ('pending','claimed')) THEN 'pending'
            WHEN bool_or(state='uncertain') THEN 'uncertain'
            WHEN bool_or(state='failed') THEN 'failed' ELSE 'revoked' END AS state
            FROM verifyd_therapy_calendar_deliveries
            WHERE notice_id=ANY(%s) GROUP BY notice_id""", ([r["notice_id"] for r in rows],))
        states = {r["notice_id"]: r["state"] for r in cur.fetchall()}
        for row in rows:
            row["push_state"] = states.get(row["notice_id"], "unavailable")
    except Exception:
        cur.execute("ROLLBACK TO SAVEPOINT therapy_calendar_native_status")
    finally:
        cur.execute("RELEASE SAVEPOINT therapy_calendar_native_status")


def start_worker(stop):
    def loop():
        while not stop.is_set():
            try:
                tick()
            except Exception as exc:
                log.warning("Therapy calendar native queue unavailable (%s)", type(exc).__name__)
            stop.wait(5)

    if enabled():
        threading.Thread(target=loop, daemon=True, name="therapy-calendar-native").start()
