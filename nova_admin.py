"""Owner fulfillment of Circle physical rewards. No Shop or point mutations."""
import hashlib
import json
import os
import re
import secrets
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Header, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, Field, StrictBool, StrictStr

import nova_coins
import nova_rewards
from database import get_db
from legacy_security import matches_otp
from trust_voice_admin import _require_admin

_OWNER = "nova-fulfillment:owner"
_HEADERS = {"Cache-Control": "private, no-store", "Pragma": "no-cache"}


class _PrivateRoute(APIRoute):
    """Authenticate before parsing. Never echo validation inputs, tokens or DB errors."""
    def get_route_handler(self):
        handle = super().get_route_handler()

        async def private(request):
            try:
                keys = request.headers.getlist("x-verifyd-admin-key")
                _require_admin(keys[0] if len(keys) == 1 and keys[0].isascii() else "")
                if os.getenv("VERIFYD_CIRCLE_RANKING_ENABLED", "").strip().lower() not in (
                        "1", "true", "on", "yes"):
                    raise HTTPException(404, "Rewards unavailable.")
                result = await handle(request)
                result.headers.update(_HEADERS)
                return result
            except RequestValidationError:
                return JSONResponse({"detail": "Check the request fields."}, 422, headers=_HEADERS)
            except HTTPException as error:
                return JSONResponse({"detail": error.detail}, error.status_code, headers=_HEADERS)
            except Exception:
                return JSONResponse({"detail": "Reward service unavailable. Refresh before retrying."},
                                    503, headers=_HEADERS)

        return private


router = APIRouter(prefix="/admin/rewards", tags=["Circle fulfillment"], route_class=_PrivateRoute)


class _Input(BaseModel, extra="forbid"):
    pass


class Code(_Input):
    code: StrictStr = Field(pattern=r"^[0-9]{6}$")


class RequestRef(_Input):
    request_id: UUID


class Resolution(RequestRef):
    action: Literal["mailed", "cancelled"]
    confirmed: StrictBool
    mailing_submitted: StrictBool
    serial: StrictStr = Field(default="", max_length=80)
    serial_confirm: StrictStr = Field(default="", max_length=80)


@router.get("")
def pending():
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""
            SELECT r.request_id, i.handle, r.level, r.created_at, r.status,
                   EXISTS(SELECT 1 FROM verifyd_nova_mail m WHERE m.request_id=r.request_id)
                       AS mailing_submitted
            FROM verifyd_circle_rank_card_requests r
            JOIN verifyd_identities i ON i.id=r.identity_id
            WHERE r.status IN ('requested','review')
            ORDER BY r.created_at, r.request_id""")
        return {"requests": [dict(row, reward=nova_rewards.RULES[row["level"]]["reward"])
                             for row in cur.fetchall()]}


@router.post("/code")
def send_code():
    # The existing sender rate limits this purpose separately from Handle review.
    from trust_voice_handle_registration import _send_challenge
    from trust_voice_admin import dashboard_review_email
    return _send_challenge(dashboard_review_email(), _OWNER, "nova-code", "owner")


def _digest(token):
    return hashlib.sha256(token.encode("ascii")).hexdigest()


@router.post("/verify")
def verify(data: Code):
    from trust_voice_handle_registration import _ensure_challenges
    _ensure_challenges()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""UPDATE verifyd_handle_challenges SET attempts=attempts+1
            WHERE owner_key=%s AND action='nova-code' AND attempts<5
              AND sent_at>NOW()-interval '10 minutes' RETURNING digest""", (_OWNER,))
        row = cur.fetchone()
        if row and matches_otp(row["digest"], data.code):
            token = secrets.token_urlsafe(32)
            cur.execute("""UPDATE verifyd_handle_challenges
                SET action='nova-session', digest=%s, sent_at=NOW() WHERE owner_key=%s""",
                        (_digest(token), _OWNER))
            return {"token": token}
    # Commit failed attempts as well.
    raise HTTPException(400, "Invalid or expired reward code.")


def _session(cur, token):
    if re.fullmatch(r"[A-Za-z0-9_-]{43}", token):
        # Serialize with lock, challenge replacement and concurrent decisions.
        cur.execute("""SELECT 1 FROM verifyd_handle_challenges
            WHERE owner_key=%s AND action='nova-session' AND digest=%s
              AND sent_at>NOW()-interval '10 minutes' FOR UPDATE""", (_OWNER, _digest(token)))
        if cur.fetchone():
            return
    raise HTTPException(403, "Verify your reward session again.")


@router.post("/lock")
def lock(token: str = Header("", alias="X-Reward-Session")):
    with get_db() as conn:
        cur = conn.cursor()
        _session(cur, token)
        cur.execute("DELETE FROM verifyd_handle_challenges WHERE owner_key=%s", (_OWNER,))
    return {"locked": True}


def _pending_request(cur, token, rid):
    _session(cur, token)
    # Lock the request first, as in nova_rewards.save. A missing mailing record
    # is meaningful: this request can be cancelled, but cannot be mailed.
    cur.execute("""SELECT level FROM verifyd_circle_rank_card_requests
        WHERE request_id=%s AND status IN ('requested','review') FOR UPDATE""", (rid,))
    row = cur.fetchone()
    if not row:
        raise HTTPException(409, "Request is no longer pending. Refresh the list.")
    cur.execute("SELECT sealed FROM verifyd_nova_mail WHERE request_id=%s FOR UPDATE", (rid,))
    return row["level"], cur.fetchone()


def _shipping(rid, level, mail):
    if not mail:
        raise HTTPException(409, "Shipping details have not been submitted.")
    try:
        payload = json.loads(nova_rewards.cipher().decrypt(mail["sealed"].encode()))
        expected = "NOVA_COIN" if level == 6 else nova_rewards.CARDS[level]
        # Original Nova requests predate the card field. No other level may omit it.
        if payload.pop("request_id") != rid or payload.pop("card", "NOVA") != expected:
            raise ValueError
        details = nova_rewards.validate(payload)
        del details["consent"]
        return details
    except Exception:
        raise HTTPException(503, "Unable to verify the saved shipping details.") from None


@router.post("/details")
def details(data: RequestRef, token: str = Header("", alias="X-Reward-Session")):
    rid = str(data.request_id)
    with get_db() as conn:
        level, mail = _pending_request(conn.cursor(), token, rid)
        return {"shipping": _shipping(rid, level, mail)}


@router.post("/resolve")
def resolve(data: Resolution, token: str = Header("", alias="X-Reward-Session")):
    rid = str(data.request_id)
    with get_db() as conn:
        cur = conn.cursor()
        level, mail = _pending_request(cur, token, rid)
        if not data.confirmed:
            raise HTTPException(422, "Confirm the selected action.")
        if bool(mail) != data.mailing_submitted:
            raise HTTPException(409, "Shipping status changed. Refresh before continuing.")
        if data.action == "mailed":
            _shipping(rid, level, mail)
            if level == 6:
                if not data.serial.strip() or data.serial != data.serial_confirm:
                    raise HTTPException(422, "Enter the same printed coin serial twice.")
                try:
                    nova_coins.issue(cur, rid, data.serial)
                except ValueError:
                    raise HTTPException(422, "Invalid or already issued coin serial.") from None
        cur.execute("""UPDATE verifyd_circle_rank_card_requests SET status=%s, updated_at=NOW()
            WHERE request_id=%s AND status IN ('requested','review') RETURNING request_id""",
                    (data.action, rid))
        if not cur.fetchone():
            raise HTTPException(409, "Request changed. Refresh before continuing.")
        # Cascades to the delivery alert. An error rolls back the entire decision.
        cur.execute("DELETE FROM verifyd_nova_mail WHERE request_id=%s", (rid,))
    return {"request_id": rid, "status": data.action}
