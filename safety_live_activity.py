"""Optional per-iPhone Safety Live Activities. Never send a call or count these as alert delivery."""
import hashlib
import re
import secrets
import time
from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore
from typing import Optional
from uuid import UUID, uuid4

from fastapi import APIRouter, Header, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from safety_delivery_logging import delivery_logger

router = APIRouter(prefix="/live-activity")
log = delivery_logger(__name__)
# The alert pipeline never waits for ActivityKit network traffic. Keep the optional queue bounded.
_workers = ThreadPoolExecutor(max_workers=2, thread_name_prefix="safety-activity")
_slots = BoundedSemaphore(64)
_TOKEN = r"^(?:[a-f0-9]{2}){16,512}$"
_PRODUCTION = "apns-production"
_GRANT = "X-Safety-Activity-Grant"


class StartToken(BaseModel, extra="forbid"):
    installation: UUID
    token_digest: str = Field(strict=True, pattern=r"^[0-9a-f]{64}$")
    start_token: str = Field(strict=True, max_length=1024, pattern=r"^(?:(?:[a-f0-9]{2}){16,512})?$")
    ios_major: int = Field(strict=True, ge=17, le=99)


class ActivityStatus(BaseModel, extra="forbid"):
    installation: UUID
    activity_key: UUID


class UpdateToken(ActivityStatus):
    update_token: str = Field(strict=True, max_length=1024, pattern=_TOKEN)


def _match(installation):
    from trust_voice_safety_native_push import _apple_match_code
    return _apple_match_code(_PRODUCTION, installation)


def _outcome(response):
    if response.is_success:
        return "accepted"
    try:
        reason = response.json().get("reason")
        if reason in ("BadDeviceToken", "DeviceTokenNotForTopic", "Unregistered", "TopicDisallowed",
                      "BadTopic", "BadPushType", "BadPriority", "BadExpirationDate", "BadMessageId",
                      "InvalidProviderToken", "ExpiredProviderToken", "TooManyRequests", "PayloadTooLarge"):
            return reason
    except Exception:
        pass
    return "rejected"


def _digest(text):
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def _seal(text):
    from trust_voice_native_calls import _token_cipher
    return _token_cipher().encrypt(text.encode("ascii")).decode("ascii")


def _open(value):
    from trust_voice_native_calls import _token_cipher
    return _token_cipher().decrypt(value.encode("ascii")).decode("ascii")


def _reply(**data):
    return JSONResponse(data, headers={"Cache-Control": "no-store"})


def _schema(cur):
    # Lazy creation only on the authenticated opt-in path. Never migrate the main registry.
    cur.execute("SELECT to_regclass('verifyd_safety_activities') AS activities")
    if cur.fetchone()["activities"]:
        return
    cur.execute("SELECT pg_advisory_xact_lock(hashtext('safety-live-activity-schema-v1'))")
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_activity_devices (
        installation UUID PRIMARY KEY, transport TEXT NOT NULL CHECK (transport='apns-production'),
        identity_id TEXT NOT NULL, session_id TEXT NOT NULL, digest TEXT NOT NULL,
        start_digest TEXT NOT NULL UNIQUE, start_cipher TEXT NOT NULL, grant_cipher TEXT NOT NULL,
        ios_major INTEGER NOT NULL,
        FOREIGN KEY (installation,transport) REFERENCES verifyd_safety_native_devices
            (installation,transport) ON DELETE CASCADE)""")
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_activities (
        activity_key UUID PRIMARY KEY, installation UUID NOT NULL REFERENCES verifyd_safety_activity_devices
            (installation) ON DELETE CASCADE,
        route TEXT NOT NULL, is_test BOOLEAN NOT NULL, started BIGINT NOT NULL,
        deadline BIGINT NOT NULL, ended BIGINT, update_digest TEXT UNIQUE, update_cipher TEXT,
        UNIQUE (installation,route))""")
    cur.execute("""CREATE INDEX IF NOT EXISTS verifyd_safety_activities_deadline
        ON verifyd_safety_activities(deadline)""")


_CURRENT = """ FROM verifyd_safety_activity_devices a
    JOIN verifyd_safety_native_devices d USING(installation,transport,identity_id,session_id,digest)
    JOIN verifyd_voice_sessions s ON s.identity_id=d.identity_id AND s.session_id=d.session_id
    JOIN verifyd_identities i ON CAST(i.id AS TEXT)=d.identity_id
    WHERE a.installation=%s AND d.transport='apns-production' AND s.revoked_at IS NULL
    AND i.status='active'"""


def _current(cur, installation, *, lock=False):
    cur.execute("SELECT a.*" + _CURRENT + (" FOR UPDATE OF a" if lock else ""), (str(installation),))
    return cur.fetchone()


def _check_grant(row, grant):
    if not row or not secrets.compare_digest(_open(row["grant_cipher"]), grant):
        raise HTTPException(401, "Safety activity enrollment required", headers={"Cache-Control": "no-store"})


def _valid_grant(grant):
    return bool(grant and re.fullmatch(r"[0-9a-f]{64}", grant))


def _token_available(cur, digest, installation, activity=None):
    # Never accept a normal Apple alert token or a token already owned by a different binding.
    cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", ("safety-activity-token:" + digest,))
    cur.execute("""SELECT 1 FROM verifyd_safety_native_devices WHERE transport='apns-production' AND digest=%s
        UNION ALL SELECT 1 FROM verifyd_safety_student_native_devices WHERE transport='apns-production' AND digest=%s
        UNION ALL SELECT 1 FROM verifyd_safety_activity_devices WHERE start_digest=%s AND (%s OR installation<>%s)
        UNION ALL SELECT 1 FROM verifyd_safety_activities WHERE update_digest=%s AND (%s OR activity_key<>%s) LIMIT 1""",
        (digest, digest, digest, activity is not None, installation, digest, activity is None, activity))
    if cur.fetchone():
        raise HTTPException(409, "Invalid activity token")


@router.post("/start-token")
def start_token(body: StartToken, authorization: Optional[str] = Header(None),
                grant: Optional[str] = Header(None, alias=_GRANT)):
    from trust_voice_safety_native_push import enabled, get_db, _installation_lock
    if not enabled():
        raise HTTPException(503, "Safety push unavailable")
    installation = str(body.installation)
    if authorization:
        from trust_voice_native_calls import _auth
        identity, session = _auth(authorization, require_pilot=False)
        if session.get("purpose") != "trust_voice_session" or grant is not None:
            raise HTTPException(403, "Persistent Safety session required")
    elif not _valid_grant(grant) or not body.start_token:
        raise HTTPException(401, "Safety activity enrollment required")
    with get_db() as conn:
        cur = conn.cursor()
        _installation_lock(cur, body, body.token_digest)
        if authorization:
            # Initial opt-in and removal always require the exact dashboard session.
            owner = (installation, _PRODUCTION, str(identity["id"]), str(session["session_id"]), body.token_digest)
            cur.execute("""SELECT 1 FROM verifyd_safety_native_devices d
                JOIN verifyd_voice_sessions s USING(identity_id,session_id)
                JOIN verifyd_identities i ON CAST(i.id AS TEXT)=d.identity_id
                WHERE d.installation=%s AND d.transport=%s AND d.identity_id=%s AND d.session_id=%s
                AND d.digest=%s AND s.revoked_at IS NULL AND i.status='active' FOR UPDATE OF d""", owner)
            if not cur.fetchone():
                raise HTTPException(409, "Check this device's registration")
            _schema(cur)
        else:
            # Background token rotation may never enroll or reactivate a revoked phone.
            cur.execute("SELECT to_regclass('verifyd_safety_activities') AS activities")
            if not cur.fetchone()["activities"]:
                raise HTTPException(401, "Safety activity enrollment required")
        existing = _current(cur, installation, lock=True)
        if not authorization:
            _check_grant(existing, grant)
            if existing["digest"] != body.token_digest:
                raise HTTPException(401, "Safety activity enrollment required")
        elif not existing or not body.start_token:
            # Drop any old occupant's activity keys and grant on sign-in changes.
            cur.execute("DELETE FROM verifyd_safety_activity_devices WHERE installation=%s", (installation,))
            if not body.start_token:
                return _reply(registered=False)
        digest = _digest(body.start_token)
        _token_available(cur, digest, installation)
        if existing:
            proof = _open(existing["grant_cipher"])
            cur.execute("""UPDATE verifyd_safety_activity_devices
                SET start_digest=%s,start_cipher=%s,ios_major=%s WHERE installation=%s""",
                (digest, _seal(body.start_token), body.ios_major, installation))
        else:
            proof = secrets.token_hex(32)
            cur.execute("""INSERT INTO verifyd_safety_activity_devices
                (installation,transport,identity_id,session_id,digest,start_digest,start_cipher,grant_cipher,ios_major)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                (*owner, digest, _seal(body.start_token), _seal(proof), body.ios_major))
        cur.execute("DELETE FROM verifyd_safety_activities WHERE deadline < %s", (int(time.time()) - 3600,))
    log.info("Safety ActivityKit start token enrolled ios=%d match=%s", body.ios_major, _match(installation))
    return _reply(registered=True, update_grant=proof)


@router.post("/status")
def activity_status(body: ActivityStatus, grant: Optional[str] = Header(None, alias=_GRANT)):
    """Read one authenticated card receipt even if iOS has not supplied its update token."""
    from trust_voice_safety_native_push import enabled, get_db
    installation, key = str(body.installation), str(body.activity_key)
    no_store = {"Cache-Control": "no-store"}
    if not enabled():
        raise HTTPException(503, "Safety push unavailable", headers=no_store)
    if not _valid_grant(grant):
        raise HTTPException(401, "Safety activity enrollment required", headers=no_store)
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("SELECT to_regclass('verifyd_safety_activities') AS activities")
        if not cur.fetchone()["activities"]:
            raise HTTPException(401, "Safety activity enrollment required", headers=no_store)
        # A single read snapshot binds this key to the current signed-in phone.
        # Never enroll a device, save a token, trigger a push or derive an end
        # from a missing key, an ordinary notification or another card.
        cur.execute("""SELECT d.grant_cipher, b.started, b.ended, b.deadline
            FROM (SELECT a.installation, a.grant_cipher""" + _CURRENT + """) d
            LEFT JOIN verifyd_safety_activities b
              ON b.installation=d.installation AND b.activity_key=%s""", (installation, key))
        row = cur.fetchone()
        _check_grant(row, grant)
    now = int(time.time())
    if (row["deadline"] is None or not 0 < row["started"] <= now < row["deadline"]
            or (row["ended"] is not None and not row["started"] <= row["ended"] <= now)):
        raise HTTPException(404, "Activity unavailable", headers=no_store)
    ended = row["ended"] is not None
    log.info("Safety ActivityKit status ended=%s age_s=%d match=%s",
             ended, now - row["started"], _match(installation))
    if ended:
        # Return the original end time so late reads never renew the green window.
        return _reply(registered=True, ended=True, ended_at=int(row["ended"]))
    return _reply(registered=True, ended=False)


@router.post("/update-token")
def update_token(body: UpdateToken, grant: Optional[str] = Header(None, alias=_GRANT)):
    from trust_voice_safety_native_push import enabled, get_db
    if not enabled():
        raise HTTPException(503, "Safety push unavailable")
    if not _valid_grant(grant):
        raise HTTPException(401, "Safety activity enrollment required")
    installation, key = str(body.installation), str(body.activity_key)
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("SELECT to_regclass('verifyd_safety_activities') AS activities")
        if not cur.fetchone()["activities"]:
            raise HTTPException(401, "Safety activity enrollment required")
        binding = _current(cur, installation, lock=True)
        _check_grant(binding, grant)
        cur.execute("""SELECT update_digest,ended FROM verifyd_safety_activities
            WHERE installation=%s AND activity_key=%s AND deadline>%s FOR UPDATE""",
            (installation, key, int(time.time())))
        item = cur.fetchone()
        if not item:
            raise HTTPException(404, "Activity unavailable")
        ended = item["ended"] is not None
        digest = _digest(body.update_token)
        changed = digest != item["update_digest"]
        if changed:
            _token_available(cur, digest, installation, key)
            cur.execute("""UPDATE verifyd_safety_activities SET update_digest=%s,update_cipher=%s
                WHERE installation=%s AND activity_key=%s""", (digest, _seal(body.update_token), installation, key))
    log.info("Safety ActivityKit update token registered ended=%s match=%s", ended, _match(installation))
    # All Clear may have reached the server before iOS woke the app with the update token.
    if ended and changed:
        _safe_send(installation, key, "end")
    if ended:
        return _reply(registered=True, ended=True, ended_at=int(item["ended"]))
    return _reply(registered=True, ended=ended)


def _payload(item, event, now):
    test = bool(item["is_test"])
    # ActivityKit orders pushes by send time. A delayed or rotated token
    # must never give an old All Clear a fresh minute on the Lock Screen.
    stamp = max(now, item["started"] + int(event == "end"))
    event_time = int(item["ended"]) if event == "end" else stamp
    aps = {"timestamp": stamp, "event": event,
           "content-state": {"phase": "active" if event == "start" else "all_clear", "sentAt": event_time}}
    if event == "start":
        aps["attributes-type"] = "SafetyActivityAttributes"
        aps["attributes"] = {"key": str(item["activity_key"]), "isTest": test}
        aps["stale-date"] = item["started"] + (120 if test else 900)
        if item["ios_major"] >= 18:
            aps["input-push-token"] = 1
        # A visible alert is required for remote start. School sounds stay on ordinary notifications.
        aps["alert"] = ({"title": "TEST ONLY · Safety", "body": "This is a private test. No school alert was sent."}
                        if test else {"title": "Safety alert", "body": "Open Safety for current instructions."})
    else:
        aps["dismissal-date"] = event_time + 60
        # Late token recovery must still end a red card without announcing
        # an expired All Clear as new.
        if event_time <= now < aps["dismissal-date"]:
            aps["alert"] = (
                {"title": "TEST ONLY · All Clear", "body": "Private test only. No school alert was sent."}
                if test else
                {"title": "All Clear", "body": "For this alert only. Check Safety for other alerts."}
            )
    return {"aps": aps}


def _safe_send(installation, key, event, *, test_sound=None):
    try:
        import httpx
        from trust_voice_native_calls import _provider_token
        from trust_voice_safety_native_push import enabled, get_db
        if not enabled():
            return
        with httpx.Client(http2=True, timeout=3, follow_redirects=False) as client:
            bearer = _provider_token()
            with get_db() as conn:
                cur = conn.cursor()
                cur.execute("""SELECT a.ios_major,a.start_digest,a.start_cipher,b.*
                    FROM verifyd_safety_activities b JOIN verifyd_safety_activity_devices a ON b.installation=a.installation
                    JOIN verifyd_safety_native_devices d ON (d.installation,d.transport,d.identity_id,d.session_id,d.digest)
                        = (a.installation,a.transport,a.identity_id,a.session_id,a.digest)
                    JOIN verifyd_voice_sessions s ON s.identity_id=d.identity_id AND s.session_id=d.session_id
                    JOIN verifyd_identities i ON CAST(i.id AS TEXT)=d.identity_id
                    WHERE a.installation=%s AND b.activity_key=%s AND d.transport='apns-production'
                        AND s.revoked_at IS NULL AND i.status='active'""", (installation, key))
                item = cur.fetchone()
            now = int(time.time())
            if not item or item["deadline"] <= now or (event == "start") != (item["ended"] is None):
                return
            kind = "start" if event == "start" else "update"
            if not item[kind + "_cipher"]:
                return
            token = _open(item[kind + "_cipher"])
            if not re.fullmatch(_TOKEN, token) or not secrets.compare_digest(_digest(token), item[kind + "_digest"]):
                return
            payload = _payload(item, event, now)
            # The sound comes from the server's accepted private alert, never
            # from client input. Token recovery uses the silent default.
            alert = payload["aps"].get("alert")
            if item["is_test"] and alert and test_sound:
                alert["sound"] = test_sound
            # Never extend the APNs storage window on token rotation. Ask for
            # an immediate, non-stored cleanup when the minute has elapsed.
            dismiss_at = payload["aps"].get("dismissal-date", 0)
            headers = {"authorization": "bearer " + bearer, "apns-push-type": "liveactivity",
                       "apns-topic": "com.verifyd.safety.push-type.liveactivity", "apns-priority": "10",
                       "apns-expiration": str(dismiss_at) if dismiss_at > now else "0"}
            response = client.post("https://api.push.apple.com/3/device/" + token,
                                   headers=headers, json=payload)
            log.info("Safety ActivityKit APNs event=%s test=%s status=%d result=%s match=%s",
                     event, item["is_test"], response.status_code, _outcome(response), _match(installation))
            if alert and "sound" in alert:
                log.info("Safety private ActivityKit sound event=%s status=%d result=%s",
                         event, response.status_code, _outcome(response))
    except Exception as exc:
        log.warning("Safety ActivityKit send unavailable error=%s", type(exc).__name__)


def _transition(cur, installation, identity, session, digest, category, tag, private):
    # Serialize repeated sends, updates and matching clears on this one installation.
    row = _current(cur, installation, lock=True)
    if not row or (row["identity_id"], row["session_id"], row["digest"]) != (identity, session, digest):
        return []
    now = int(time.time())
    test = bool(private)
    route = _digest(tag)
    if not test:
        # A school's broadcast may have been closed, revoked, or superseded while queued.
        alert = tag.removeprefix("verifyd-broadcast-")
        cur.execute("""SELECT 1 FROM verifyd_safety_broadcasts b
            JOIN verifyd_safety_broadcast_recipients r ON r.alert_id=b.alert_id
            WHERE r.recipient_id=%s AND r.revoked_at IS NULL AND b.district_origin_id IS NULL
            AND ((b.alert_id=%s AND b.category<>'all_clear' AND b.closed_at IS NULL AND %s='urgent')
            OR (b.parent_alert_id=%s AND b.category='all_clear' AND %s='all_clear'))""",
            (identity, alert, category, alert, category))
        if not cur.fetchone():
            return []
    if category == "urgent":
        cur.execute("""INSERT INTO verifyd_safety_activities
            (activity_key,installation,route,is_test,started,deadline) VALUES (%s,%s,%s,%s,%s,%s)
            ON CONFLICT (installation,route) DO NOTHING RETURNING activity_key""",
            (str(uuid4()), installation, route, test, now, now + (120 if test else 28800)))
        created = cur.fetchone()
        return [(str(created["activity_key"]), "start")] if created else []
    # Private test All Clear targets only this phone's unexpired private tests.
    # A real All Clear must match the original parent broadcast route exactly.
    cur.execute("""UPDATE verifyd_safety_activities SET ended=%s
        WHERE installation=%s AND is_test=%s AND (route=%s OR is_test)
        AND ended IS NULL AND deadline>%s RETURNING activity_key,update_cipher""",
        (now, installation, test, route, now))
    # A missing update token still leaves a committed receipt for the phone.
    return [(str(r["activity_key"]) if r["update_cipher"] else None, "end") for r in cur.fetchall()]


def _process(installation, identity, session, digest, category, tag, private, queued, *, test_sound=None):
    try:
        from trust_voice_safety_native_push import enabled, get_db
        if not enabled() or time.monotonic() - queued > 15:
            return
        with get_db() as conn:
            cur = conn.cursor()
            cur.execute("SELECT to_regclass('verifyd_safety_activities') AS activities")
            if not cur.fetchone()["activities"]:
                return
            sends = _transition(cur, installation, identity, session, digest, category, tag, private)
        for key, event in sends:
            if key is None:
                log.info("Safety ActivityKit end committed without update token match=%s", _match(installation))
                continue
            # Limit the extra tone to one unambiguous private transition.
            # A single clear can close multiple outstanding test cards.
            if private and len(sends) == 1 and test_sound:
                _safe_send(installation, key, event, test_sound=test_sound)
            else:
                _safe_send(installation, key, event)
    except Exception as exc:
        log.warning("Safety ActivityKit unavailable error=%s", type(exc).__name__)


def after_alert(installation, identity, session, digest, category, tag, *, private=False, test_sound=None):
    """Only called for already authorized, exact production registrations. Never select recipients."""
    try:
        if (category not in ("urgent", "all_clear") or not session or
                not re.fullmatch(r"[a-f0-9]{64}", digest) or
                not re.fullmatch(r"safety-test-[0-9a-f-]{36}" if private else
                                 r"verifyd-broadcast-ssbc_[a-f0-9]{32}", tag)):
            return
        args = (str(UUID(str(installation))), str(identity), str(session), digest, category, tag, private, time.monotonic())
        if private:  # The private test already runs in its own background task.
            _process(*args, test_sound=test_sound)
        elif _slots.acquire(blocking=False):
            try:
                future = _workers.submit(_process, *args)
            except Exception:
                _slots.release()
                raise
            future.add_done_callback(lambda _: _slots.release())
        else:
            log.warning("Safety ActivityKit queue full")
    except Exception as exc:
        log.warning("Safety ActivityKit skipped error=%s", type(exc).__name__)
