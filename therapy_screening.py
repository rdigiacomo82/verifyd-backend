"""Single-use advance verification by a vetted, independent dashboard reviewer.

The registry is corroborating evidence only. Store a fingerprint of the reviewed
values and the reviewer's attestations, never a copy of the registry response.
"""
import hashlib
import json
import os
import re
import unicodedata
import uuid
from datetime import date

from fastapi import HTTPException
from pydantic import BaseModel, Field, StrictBool, StrictStr

_STATES = set("AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY AS GU MP PR VI".split())


def enabled():
    return os.getenv("VERIFYD_THERAPY_VALIDATOR_ENABLED", "").strip().lower() in ("1","true","yes","on")


def schema(cur):
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_therapy_clearances (
        id TEXT PRIMARY KEY,
        identity_id TEXT NOT NULL REFERENCES verifyd_identities(id) ON DELETE CASCADE,
        reviewer_id TEXT NOT NULL, reviewer_binding TEXT NOT NULL,
        fingerprint TEXT NOT NULL, valid_through DATE NOT NULL,
        identity_confirmed BOOLEAN NOT NULL, license_confirmed BOOLEAN NOT NULL,
        adult_test_only_confirmed BOOLEAN NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), expires_at TIMESTAMPTZ NOT NULL,
        cancelled_at TIMESTAMPTZ, used_at TIMESTAMPTZ,
        CHECK (reviewer_id <> identity_id)
    )""")
    cur.execute("""CREATE UNIQUE INDEX IF NOT EXISTS idx_therapy_clearance_open
        ON verifyd_therapy_clearances(identity_id)
        WHERE used_at IS NULL AND cancelled_at IS NULL""")
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_therapy_screenings (
        identity_id TEXT PRIMARY KEY REFERENCES verifyd_identities(id) ON DELETE CASCADE,
        submitted_at TIMESTAMPTZ NOT NULL, result TEXT NOT NULL,
        clearance_id TEXT REFERENCES verifyd_therapy_clearances(id) ON DELETE CASCADE,
        checked_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )""")


class Preverification(BaseModel, extra="forbid"):
    handle: StrictStr = Field(min_length=1, max_length=100)
    email: StrictStr = Field(min_length=3, max_length=254)
    display_name: StrictStr = Field(min_length=2, max_length=100)
    professional_role: StrictStr = Field(min_length=2, max_length=90)
    license_jurisdiction: StrictStr = Field(pattern="^[a-zA-Z]{2}$")
    licensing_board: StrictStr = Field(min_length=3, max_length=120)
    license_number: StrictStr = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9.\- /#]{2,79}$")
    npi: StrictStr = Field(pattern="^[0-9]{10}$")
    taxonomy_code: StrictStr = Field(pattern="^[A-Za-z0-9]{10}$")
    valid_through: StrictStr = Field(pattern="^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
    identity_confirmed: StrictBool
    license_confirmed: StrictBool
    adult_test_only_confirmed: StrictBool


class Cancellation(BaseModel, extra="forbid"):
    id: StrictStr = Field(min_length=32, max_length=36)


def _norm(value):
    return ' '.join(unicodedata.normalize('NFC', value).lower().split())


def _fingerprint(person, payload, taxonomy):
    values = (person["id"], person["email_lower"], person["handle"], payload.display_name,
              payload.professional_role, payload.license_jurisdiction, payload.licensing_board,
              payload.license_number, payload.npi, taxonomy)
    return hashlib.sha256(json.dumps([_norm(v) for v in values]).encode()).hexdigest()


def _reviewer(cur, actor):
    cur.execute("""SELECT handle,email_lower FROM verifyd_identities WHERE id=%s
        AND status='active' AND email_verified=TRUE FOR SHARE""", (actor,))
    return cur.fetchone()


def _independent(person, reviewer, actor):
    from therapy_owner_review import _destination, dashboard_review_email
    return (reviewer and actor != person["id"] and
            person["email_lower"] not in (reviewer["email_lower"], _destination(reviewer),
                                           dashboard_review_email()))


def save(cur, actor, data):
    from trust_voice_therapy_professionals import _ROLES
    from therapy_owner_review import _binding
    invalid = HTTPException(422, "Check the credential details and attestations.")
    if (not (data.identity_confirmed and data.license_confirmed and data.adult_test_only_confirmed)
            or data.professional_role not in _ROLES or data.license_jurisdiction.upper() not in _STATES
            or len(data.display_name.strip()) < 2 or len(data.licensing_board.strip()) < 3
            or len(data.license_number.strip()) < 3):
        raise invalid
    try:
        valid = date.fromisoformat(data.valid_through)
    except ValueError:
        raise invalid
    reviewer = _reviewer(cur, actor)
    cur.execute("""SELECT id,handle,email_lower FROM verifyd_identities
        WHERE handle_lower=%s AND email_lower=%s AND email_verified=TRUE AND status='active'
        FOR UPDATE""", (data.handle.strip().removeprefix('@').lower(), data.email.strip().lower()))
    person = cur.fetchone()
    if not person:
        raise HTTPException(404, "Check the active account and verified email.")
    if not _independent(person, reviewer, actor):
        raise HTTPException(409, "Independent review required.")
    uid = person["id"]
    cur.execute("SELECT 1 FROM verifyd_therapy_professional_applications WHERE identity_id=%s", (uid,))
    if cur.fetchone():
        raise HTTPException(409, "This account already applied.")
    cur.execute("""UPDATE verifyd_therapy_clearances SET cancelled_at=NOW()
        WHERE identity_id=%s AND cancelled_at IS NULL AND used_at IS NULL
        AND (expires_at<=NOW() OR valid_through<=CURRENT_DATE)""", (uid,))
    ref = str(uuid.uuid4())
    cur.execute("""INSERT INTO verifyd_therapy_clearances
        (id,identity_id,reviewer_id,reviewer_binding,fingerprint,valid_through,
        identity_confirmed,license_confirmed,adult_test_only_confirmed,expires_at)
        SELECT %s,%s,%s,%s,%s,%s,TRUE,TRUE,TRUE,LEAST(NOW()+interval '24 hours',CAST(%s AS date)::timestamptz)
        WHERE CAST(%s AS date)>CURRENT_DATE ON CONFLICT DO NOTHING RETURNING id""",
        (ref, uid, actor, _binding(reviewer), _fingerprint(person,data,data.taxonomy_code), valid, valid, valid))
    if not cur.fetchone():
        raise HTTPException(409, "Check the expiration date or existing preverification.")
    return {"id": ref}


def cancel(cur, actor, data):
    cur.execute("""UPDATE verifyd_therapy_clearances SET cancelled_at=NOW()
        WHERE reviewer_id=%s AND id=%s AND cancelled_at IS NULL AND used_at IS NULL
        RETURNING id""", (actor, data.id))
    if not cur.fetchone():
        raise HTTPException(409, "Refresh to check the current preverification.")
    return {"cancelled": True}


def dashboard(cur, actor, rows):
    cur.execute("""SELECT c.id,i.handle,c.expires_at
        FROM verifyd_therapy_clearances c JOIN verifyd_identities i ON i.id=c.identity_id
        WHERE c.reviewer_id=%s AND c.cancelled_at IS NULL AND c.used_at IS NULL
        AND c.expires_at>NOW() AND c.valid_through>CURRENT_DATE ORDER BY c.expires_at""", (actor,))
    active = [dict(id=x["id"],handle=x["handle"],expires_at=x["expires_at"].isoformat())
              for x in cur.fetchall()]
    cur.execute("""SELECT s.identity_id,s.result FROM verifyd_therapy_screenings s
        JOIN verifyd_therapy_professional_applications a ON a.identity_id=s.identity_id
          AND a.submitted_at=s.submitted_at WHERE a.status='pending'""")
    results = {r['identity_id']:r['result'] for r in cur.fetchall()}
    for row in rows:
        row['screening'] = results.get(row['identity_id'], 'not_screened')
    return dict(validator=True, clearances=active)


def screen(user, app):
    """Do network I/O before acquiring the application transaction locks."""
    from trust_voice_therapy_professionals import _registry_lookup, _npi_limit, _npi_result
    if not app.npi:
        return 'missing_npi'
    try:
        _npi_limit(user)
        data = _registry_lookup(app.npi)
        result = _npi_result(data, app.npi, app.display_name)
        if result != 'match':
            return result
        record = data["results"][0]
        tax = record.get("taxonomies")
        if not isinstance(tax, list) or any(not isinstance(t,dict) for t in tax):
            return 'license_unconfirmed'
        main = [t for t in tax if t.get("primary") is True]
        state = app.license_jurisdiction.strip().upper()
        if (len(main)!=1 or state not in _STATES or main[0].get("state")!=state
                or not isinstance(main[0].get("license"),str)
                or _norm(main[0]["license"]) != _norm(app.license_number)):
            return 'license_unconfirmed'
        code = main[0].get("code")
        if not isinstance(code,str) or not re.fullmatch("[A-Z0-9]{10}", code):
            return 'license_unconfirmed'
        return ('match', code)
    except (HTTPException, ValueError, KeyError, TypeError, AttributeError, IndexError, RecursionError):
        return 'unavailable'


def finish(cur, user, app, submitted_at, result):
    from trust_voice_therapy_professionals import _admin_ids, _record_decision, Decision
    from therapy_owner_review import _binding, _destination
    # The applicant row is already locked. Consume a clearance on the first
    # submission, even if it mismatches. Never carry it into a later reapplication.
    cur.execute("""UPDATE verifyd_therapy_clearances SET used_at=NOW()
        WHERE identity_id=%s AND cancelled_at IS NULL AND used_at IS NULL
        RETURNING *, expires_at>clock_timestamp() AND valid_through>CURRENT_DATE AS fresh""",(user,))
    c = cur.fetchone()
    approved = False
    if isinstance(result,tuple) and result[0]=='match':
        taxonomy = result[1]
        result = 'needs_verification'
        if c and c["fresh"] and c["reviewer_id"] in _admin_ids():
            actor = c["reviewer_id"]
            reviewer = _reviewer(cur,actor)
            cur.execute("SELECT id,handle,email_lower FROM verifyd_identities WHERE id=%s", (user,))
            person = cur.fetchone()
            if (_independent(person,reviewer,actor) and _binding(reviewer)==c["reviewer_binding"]
                    and c["identity_confirmed"] and c["license_confirmed"] and c["adult_test_only_confirmed"]
                    and _fingerprint(person,app,taxonomy)==c["fingerprint"]):
                cur.execute("""SELECT 1 FROM verifyd_therapy_professional_applications
                    WHERE identity_id<>%s AND (npi=%s OR (upper(license_jurisdiction)=%s
                        AND lower(license_number)=lower(%s))) LIMIT 1""",
                    (user,app.npi,app.license_jurisdiction.strip().upper(),app.license_number.strip()))
                if cur.fetchone():
                    result = 'duplicate'
                else:
                    decision = Decision(action="approve",credential_verified=c["license_confirmed"],
                        adult_test_only_confirmed=c["adult_test_only_confirmed"],
                        reason="Automatic approval following independent identity and board verification and a matching NPI check.")
                    _record_decision(cur, actor, user, decision, submitted_at.isoformat(), _destination(reviewer), automatic=True)
                    result, approved = 'approved', True
            else:
                result = 'verification_changed'
    cur.execute("""INSERT INTO verifyd_therapy_screenings(identity_id,submitted_at,result,clearance_id)
        VALUES (%s,%s,%s,%s) ON CONFLICT(identity_id) DO UPDATE SET submitted_at=EXCLUDED.submitted_at,
        result=EXCLUDED.result,clearance_id=EXCLUDED.clearance_id,checked_at=NOW()""",
        (user, submitted_at, result, c["id"] if c else None))
    return approved


def expired(cur, user):
    cur.execute("""SELECT 1 FROM verifyd_therapy_screenings s
        JOIN verifyd_therapy_clearances c ON c.id=s.clearance_id
        WHERE s.identity_id=%s AND s.result='approved' AND c.valid_through<=CURRENT_DATE""", (user,))
    return bool(cur.fetchone())
