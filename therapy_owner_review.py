"""Owner dashboard access for existing, independent Therapy reviewers only."""
import hashlib
import os
import re
import secrets
from typing import Literal

from fastapi import APIRouter, BackgroundTasks, Header, HTTPException
import therapy_screening as screening
import admin_review_withdrawals as withdrawals
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, Field, StrictBool, StrictStr

from database import get_db
from legacy_security import matches_otp
from trust_voice_admin import _require_admin, dashboard_review_email

_HEADERS = {"Cache-Control": "private, no-store", "Pragma": "no-cache"}
_PREFIX = "therapy-review:"
_SESSION = "X-Therapy-Review-Session"


class _OwnerRoute(APIRoute):
    def get_route_handler(self):
        handle = super().get_route_handler()

        async def private(request):
            from trust_voice_therapy_professionals import _require_enabled
            try:
                keys = request.headers.getlist("x-verifyd-admin-key")
                _require_admin(keys[0] if len(keys) == 1 and keys[0].isascii() else "")
                _require_enabled()
                if len(request.headers.getlist(_SESSION)) > 1:
                    raise HTTPException(403, "Verify the reviewer again.")
                response = await handle(request)
                response.headers.update(_HEADERS)
                return response
            except RequestValidationError:
                return JSONResponse({"detail": "Check the review fields."}, 422, headers=_HEADERS)
            except HTTPException as exc:
                return JSONResponse({"detail": exc.detail}, exc.status_code, headers=_HEADERS)
            except Exception:
                return JSONResponse({"detail": "Review unavailable. Refresh before retrying."},
                                    503, headers=_HEADERS)
        return private


router = APIRouter(prefix="/owner", route_class=_OwnerRoute)


class Reviewer(BaseModel, extra="forbid"):
    handle: StrictStr = Field(min_length=1, max_length=100)


class Challenge(Reviewer):
    code: StrictStr = Field(pattern=r"^[0-9]{6}$")


class Resolution(BaseModel, extra="forbid"):
    identity_id: StrictStr = Field(min_length=1, max_length=160)
    submitted_at: StrictStr = Field(min_length=1, max_length=64)
    action: Literal["approve", "reject"]
    confirmed: StrictBool
    credential_verified: StrictBool
    adult_test_only_confirmed: StrictBool
    reason: StrictStr = Field(default="", max_length=500)


def _digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _dashboard_owner(person):
    owner = os.getenv("VERIFYD_DASHBOARD_THERAPY_REVIEWER", "").strip()
    return bool(owner and owner == person["handle"])


def _destination(person):
    # A dashboard alias is only a delivery preference for a pre-authorized owner.
    # It never adds an ID to the allowlist or reroutes independent reviewers.
    if _dashboard_owner(person):
        return dashboard_review_email()
    return person["email_lower"]


def _binding(person):
    return _digest(person["email_lower"] + "\n" + person["handle"] + "\n" + _destination(person))


def _eligible(cur):
    from trust_voice_therapy_professionals import _admin_ids
    ids = sorted(_admin_ids())
    if not ids:
        return []
    params = ",".join(["%s"] * len(ids))
    cur.execute(f"""SELECT id,handle,email_lower FROM verifyd_identities
        WHERE id IN ({params}) AND status='active' AND email_verified=TRUE
        ORDER BY handle""", tuple(ids))
    return [p for p in cur.fetchall() if p["email_lower"].count("@") == 1]


def _find(cur, handle):
    for person in _eligible(cur):
        if person["handle"] == handle:
            return person
    raise HTTPException(403, "Choose an authorized reviewer.")


@router.get("/reviewers")
def reviewers():
    # Only the fixed, verified destinations may receive a challenge.
    with get_db() as conn:
        people = _eligible(conn.cursor())
    return {"reviewers": [{"handle": p["handle"], "email_hint": _destination(p)[:1]
                           + "•••@" + _destination(p).split("@")[1]} for p in people]}


@router.post("/code")
def send_code(data: Reviewer):
    from trust_voice_handle_registration import _send_challenge
    with get_db() as conn:
        person = _find(conn.cursor(), data.handle)
    return _send_challenge(_destination(person), _PREFIX + person["id"],
                           "therapy-code", _binding(person))


@router.post("/verify")
def verify(data: Challenge):
    from trust_voice_handle_registration import _ensure_challenges
    _ensure_challenges()
    with get_db() as conn:
        cur = conn.cursor()
        person = _find(cur, data.handle)
        key = _PREFIX + person["id"]
        cur.execute("""UPDATE verifyd_handle_challenges SET attempts=attempts+1
            WHERE owner_key=%s AND action='therapy-code' AND handle_lower=%s AND attempts<5
              AND sent_at>NOW()-interval '10 minutes' RETURNING digest""", (key, _binding(person)))
        row = cur.fetchone()
        if row and matches_otp(row["digest"], data.code):
            token = secrets.token_urlsafe(32)
            cur.execute("""UPDATE verifyd_handle_challenges
                SET action='therapy-session',digest=%s,sent_at=NOW() WHERE owner_key=%s""",
                        (_digest(token), key))
            return {"token": token}
    # Failed attempts must also commit.
    raise HTTPException(400, "Invalid or expired reviewer code.")


def _actor(cur, token):
    from trust_voice_therapy_professionals import _admin
    if re.fullmatch(r"[A-Za-z0-9_-]{43}", token):
        cur.execute("""SELECT owner_key,handle_lower FROM verifyd_handle_challenges
            WHERE action='therapy-session' AND digest=%s
            AND sent_at>NOW()-interval '10 minutes' FOR UPDATE""", (_digest(token),))
        row = cur.fetchone()
        if row and row["owner_key"].startswith(_PREFIX):
            actor = row["owner_key"][len(_PREFIX):]
            _admin(actor)
            cur.execute("""SELECT handle,email_lower FROM verifyd_identities
                WHERE id=%s AND status='active' AND email_verified=TRUE FOR SHARE""", (actor,))
            person = cur.fetchone()
            if person and row["handle_lower"] == _binding(person):
                return actor, _destination(person), _dashboard_owner(person)
    raise HTTPException(403, "Verify the reviewer again.")


@router.post("/lock")
def lock(token: str = Header("", alias=_SESSION)):
    with get_db() as conn:
        cur = conn.cursor()
        actor, destination, _ = _actor(cur, token)
        cur.execute("DELETE FROM verifyd_handle_challenges WHERE owner_key=%s", (_PREFIX + actor,))
    return {"locked": True}


@router.get("/pending")
def pending(token: str = Header("", alias=_SESSION), background_tasks: BackgroundTasks = None):
    from trust_voice_therapy_professionals import _schema, _display
    _schema()
    with get_db() as conn:
        cur = conn.cursor()
        actor, destination, can_withdraw = _actor(cur, token)
        cur.execute("""SELECT a.identity_id,i.email_lower,i.handle,i.display_name AS account_name,
            i.status AS account_status,i.email_verified,a.display_name,a.professional_role,
            a.specialty,a.organization,a.license_jurisdiction,a.licensing_board,
            a.license_number,a.npi,a.status,a.submitted_at
            FROM verifyd_therapy_professional_applications a
            JOIN verifyd_identities i ON i.id=a.identity_id
            WHERE a.status='pending' ORDER BY a.submitted_at,a.identity_id""")
        rows = []
        for record in cur.fetchall():
            row = _display(record)
            email = row.pop("email_lower")
            row["can_review"] = row["identity_id"] != actor and email != destination
            rows.append(row)
        extra = screening.dashboard(cur, actor, rows) if screening.enabled() else {}
        from admin_review_trials import card
        from trust_voice_therapy_professionals import approval_mail_enabled
        if approval_mail_enabled():
            extra["approval_email"] = True
        rows = card(cur,"therapy") + rows
        from admin_review_history import recent
        history = recent(cur, "therapy")
    if extra and background_tasks is not None:
        from therapy_review_alerts import deliver
        background_tasks.add_task(deliver)
    return {"applications": rows, "total": len(rows), "history": history,
            "can_withdraw": can_withdraw, **extra}


@router.post("/withdraw")
def withdraw(data: withdrawals.TherapyWithdrawal, token: str = Header("", alias=_SESSION)):
    from trust_voice_therapy_professionals import _schema
    _schema()
    with get_db() as conn:
        cur = conn.cursor()
        actor, _, allowed = _actor(cur, token)
        if not allowed:
            raise HTTPException(403, "Dashboard owner verification required.")
        withdrawals.therapy(cur, actor, data)
    return withdrawals.result(data.identity_id)


def _advance(token, data, operation):
    from trust_voice_therapy_professionals import _schema
    if not screening.enabled():
        raise HTTPException(404, "Advance verification unavailable.")
    _schema()
    with get_db() as conn:
        cur = conn.cursor()
        actor, _, _ = _actor(cur, token)
        return operation(cur, actor, data)


@router.post("/preverify")
def preverify(data: screening.Preverification, token: str = Header("", alias=_SESSION)):
    return _advance(token, data, screening.save)


@router.post("/cancel-preverification")
def cancel_preverification(data: screening.Cancellation, token: str = Header("", alias=_SESSION)):
    return _advance(token, data, screening.cancel)


@router.post("/decision")
def decide(data: Resolution, token: str = Header("", alias=_SESSION), background_tasks: BackgroundTasks = None):
    from trust_voice_therapy_professionals import _schema, _record_decision, Decision
    _schema()
    with get_db() as conn:
        cur = conn.cursor()
        actor, destination, _ = _actor(cur, token)
        if not data.confirmed:
            raise HTTPException(422, "Confirm your decision.")
        approve = data.action == "approve"
        payload = Decision(action=data.action, credential_verified=approve and data.credential_verified,
                           adult_test_only_confirmed=approve and data.adult_test_only_confirmed,
                           reason="" if approve else data.reason)
        from admin_review_trials import THERAPY, record, delivery_status
        if data.identity_id == THERAPY:
            if approve and not (data.credential_verified and data.adult_test_only_confirmed):
                raise HTTPException(422, "Confirm both test acknowledgments.")
            if not approve and len(data.reason.strip()) < 3:
                raise HTTPException(422, "Provide a test reason.")
            status = record(cur,"therapy",actor,data.action,data.submitted_at)
            result = None
        else:
            result = _record_decision(cur, actor, data.identity_id, payload, data.submitted_at, destination)
    if result is None:
        return {"status":status,"applicant_id":THERAPY,"notification_created":False,
                "applicant_email":delivery_status("therapy"),"is_test":True}
    if background_tasks is not None and result.get("applicant_email") == "queued":
        from therapy_approval_mail import deliver
        background_tasks.add_task(deliver)
    return result
