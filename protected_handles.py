"""Organization claims. Only a reviewed, email-bound activation can allocate a protected identity."""
import hashlib
import re
import uuid
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field, StrictBool

from database import get_db, is_valid_email
from emailer import _send, BACKEND_URL
from legacy_security import matches_otp
from trust_voice_admin import _require_admin

from contextlib import asynccontextmanager
import asyncio

@asynccontextmanager
async def startup(app):
    from trust_voice_identity import _ensure_identity_schema, _feature_enabled
    if _feature_enabled():
        await asyncio.to_thread(_ensure_identity_schema)
    yield

router = APIRouter(prefix="/organization",lifespan=startup)
SUPPORT = "support@vfvid.com"
URL = BACKEND_URL.rstrip("/") + "/trust-voice/organization"
SEEDS = """irs usirs internalrevenueservice socialsecurity ssa usps fbi cia nasa dhs fema
usagov whitehouse usgovernment treasury usdepartmentofstate ftc secgov cdc fda usda
nycgov nycdoe nycps nypd fdny nycpublicschools verizon verizonwireless attmobile
tmobile apple microsoft google gmail alphabetinc amazon aws amazonwebservices meta
facebook instagram whatsapp tiktok twitter youtube netflix disney walmart target
paypal venmo cashapp zelle bankofamerica chase jpmorgan wellsfargo citibank mastercard
visa americanexpress fedex ups dhl costco tesla spacex openai chatgpt linkedin
samsung adobe intel ibm oracle cisco uber airbnb nike adidas coca_cola pepsi
redcross unicef unitednations harvard mit stanford nyu mayoclinic paddlezlam""".split()

def install(cur):
    cur.execute("SELECT to_regprocedure('vf_org_candidates_v2(text)') AS installed")
    if cur.fetchone()["installed"]:
        return
    cur.execute("""
    CREATE TABLE IF NOT EXISTS vf_org_names(name text PRIMARY KEY);
    CREATE TABLE IF NOT EXISTS vf_org_requests(
      id text PRIMARY KEY, name text NOT NULL, email text NOT NULL, evidence jsonb NOT NULL,
      state text NOT NULL DEFAULT 'pending', created timestamptz DEFAULT now(),
      reviewed timestamptz, identity_id text UNIQUE, notified boolean DEFAULT false);
    CREATE UNIQUE INDEX IF NOT EXISTS vf_org_open ON vf_org_requests(name,email)
      WHERE state IN ('pending','approved');
    CREATE UNIQUE INDEX IF NOT EXISTS vf_org_winner ON vf_org_requests(name)
      WHERE state IN ('approved','active');
    CREATE TABLE IF NOT EXISTS vf_org_log(
      event_at timestamptz DEFAULT now(), request_id text, action text, name text);
    CREATE OR REPLACE FUNCTION vf_org_key(n text) RETURNS text LANGUAGE sql IMMUTABLE AS $$
      SELECT translate(replace(lower(n),'_',''),'013457','oieast')
    $$;
    CREATE INDEX IF NOT EXISTS vf_org_names_key ON vf_org_names(vf_org_key(name));
    -- Keep the original key too: a digit may belong to the brand or be a lookalike.
    CREATE OR REPLACE FUNCTION vf_org_candidates_v2(n text) RETURNS SETOF text
    LANGUAGE sql IMMUTABLE AS $
      WITH raw AS (SELECT replace(lower(n),'_','') AS s),
      variants AS (
        SELECT s FROM raw UNION SELECT btrim(s,'0123456789') FROM raw
      ), stripped AS (
        SELECT s FROM variants UNION
        SELECT regexp_replace(s,
          '^(official|real|the)|(official|support|helpdesk|help|service|customerservice|care|admin|team|verified|gov|llc|inc|corp|usa)    CREATE OR REPLACE FUNCTION vf_protect_name() RETURNS trigger LANGUAGE plpgsql AS $$
    BEGIN
      IF TG_OP='UPDATE' AND NEW.handle_lower=OLD.handle_lower
         AND lower(NEW.handle)=OLD.handle_lower AND NEW.email_lower=OLD.email_lower
         AND NOT (OLD.status='handle_only' AND NEW.status='active') THEN RETURN NEW; END IF;
      IF lower(NEW.handle)<>NEW.handle_lower THEN
        RAISE EXCEPTION 'Inconsistent handle' USING ERRCODE='23514';
      END IF;
      IF vf_is_protected(NEW.handle_lower) AND NOT EXISTS(
        SELECT FROM vf_org_requests WHERE name=NEW.handle_lower AND email=NEW.email_lower
        AND identity_id=NEW.id AND state='active' AND NEW.email_verified
      ) THEN RAISE EXCEPTION 'Organization approval required' USING ERRCODE='23514'; END IF;
      RETURN NEW;
    END $$;
    DO $$ BEGIN
      IF NOT EXISTS(SELECT FROM pg_trigger WHERE tgname='vf_protect_name_trigger'
        AND tgrelid='verifyd_identities'::regclass) THEN
        CREATE TRIGGER vf_protect_name_trigger BEFORE INSERT OR UPDATE OF handle,handle_lower,email_lower,status
        ON verifyd_identities FOR EACH ROW EXECUTE FUNCTION vf_protect_name();
      END IF;
    END $$;
    """)
    cur.execute("INSERT INTO vf_org_names SELECT unnest(%s::text[]) ON CONFLICT DO NOTHING",(SEEDS,))

def protected(cur,name):
    cur.execute("SELECT vf_is_protected(%s) AS protected",(name,))
    return cur.fetchone()["protected"]

def referral(name):
    link = URL + "?handle=" + name
    return dict(error="organization_review_required", application_url=link,
                message="Reserved for an authorized organization. Apply at " + link)

def guard(name):
    from trust_voice_identity import _ensure_identity_schema
    _ensure_identity_schema()
    with get_db() as conn:
        if protected(conn.cursor(),name):
            raise HTTPException(409,referral(name))

def admin_key(x_verifyd_admin_key: str = Header(default="",alias="X-VeriFYD-Admin-Key")):
    _require_admin(x_verifyd_admin_key)

@router.post("/review-code",dependencies=[Depends(admin_key)])
def review_code():
    from trust_voice_handle_registration import _send_challenge
    return _send_challenge(SUPPORT,"org-review:owner","org-review","owner")

class ReviewCode(BaseModel):
    code: str = Field(pattern=r"^[0-9]{6}$")

@router.post("/review-session",dependencies=[Depends(admin_key)])
def review_session(data: ReviewCode):
    from trust_voice_handle_registration import _ensure_challenges
    _ensure_challenges()
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("""UPDATE verifyd_handle_challenges SET attempts=attempts+1 WHERE
            owner_key='org-review:owner' AND action='org-review' AND attempts<5
            AND sent_at>now()-interval '10 minutes' RETURNING digest""")
        challenge=cur.fetchone()
        if challenge and matches_otp(challenge["digest"],data.code):
            import secrets
            token=secrets.token_urlsafe(32)
            cur.execute("""UPDATE verifyd_handle_challenges SET action='org-session',digest=%s,
                sent_at=now() WHERE owner_key='org-review:owner'""",
                (hashlib.sha256(token.encode()).hexdigest(),))
            return JSONResponse({"token":token},headers={"Cache-Control":"no-store"})
    raise HTTPException(401,"Invalid or expired review code.")

def owner(admin=Depends(admin_key),session: str = Header(default="",alias="X-Review-Session")):
    if not session:
        raise HTTPException(401,"Review session required.")
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("""SELECT 1 FROM verifyd_handle_challenges WHERE owner_key='org-review:owner'
            AND action='org-session' AND digest=%s AND sent_at>now()-interval '10 minutes'""",
            (hashlib.sha256(session.encode()).hexdigest(),))
        if not cur.fetchone():
            raise HTTPException(401,"Review session expired. Request a new code.")

class Contact(BaseModel):
    handle: str = Field(max_length=25)
    email: str = Field(max_length=254)
    purpose: Literal["apply","activate"]

class Proof(Contact):
    code: str = Field(pattern=r"^[0-9]{6}$")
    authorized: StrictBool
    organization: str = Field(default="",max_length=140)
    category: Literal["Business","Government","Education","Healthcare","Nonprofit","Other"]="Business"
    representative: str = Field(default="",max_length=120)
    role: str = Field(default="",max_length=100)
    website: str = Field(default="",max_length=250)
    phone: str = Field(default="",max_length=40)
    jurisdiction: str = Field(default="",max_length=100)
    registration: str = Field(default="",max_length=120)
    evidence: str = Field(default="",max_length=2500)

def contact(data):
    from trust_voice_identity import _require_enabled,_validate_handle
    from trust_voice_handle_registration import _ensure_challenges
    _require_enabled()
    name = _validate_handle(data.handle)[1]
    email = data.email.strip().lower()
    if not is_valid_email(email) or not re.fullmatch(r"[a-z0-9._%+-]+@[a-z0-9.-]+",email):
        raise HTTPException(422,"Use a valid work address.")
    _ensure_challenges()
    from trust_voice_identity import _school_managed_handle_reserved, _handle_history_reserved
    with get_db() as conn:
        cur=conn.cursor()
        if _school_managed_handle_reserved(cur,name) or _handle_history_reserved(cur,name):
            raise HTTPException(409,"This handle is unavailable.")
        if data.purpose=="activate":
            cur.execute("SELECT 1 FROM vf_org_requests WHERE name=%s AND email=%s AND state='approved'",(name,email))
            if not cur.fetchone():
                raise HTTPException(409,"Check the approval email and handle.")
    return name,email,"org:"+hashlib.sha256(email.encode()).hexdigest()

@router.post("/code")
def code(data: Contact):
    from trust_voice_handle_registration import _send_challenge
    name,email,key=contact(data)
    return _send_challenge(email,key,"org-"+data.purpose,name)

def notify(rid):
    # No applicant-controlled text, evidence or credentials in review mail.
    accepted=_send({"from":"VeriFYD <noreply@vfvid.com>","to":[SUPPORT],
        "subject":"VeriFYD organization review "+rid,
        "html":f'<p>New verified-email application. Case {rid}.</p><a href="{URL}?review={rid}">Review with administrator credentials</a>'})
    if accepted:
        with get_db() as conn:
            conn.cursor().execute("UPDATE vf_org_requests SET notified=true WHERE id=%s",(rid,))
    return bool(accepted)

def activate(cur,name,email):
    from trust_voice_identity import _now_iso,_handle_history_reserved,_school_managed_handle_reserved
    cur.execute("""SELECT id FROM vf_org_requests WHERE name=%s AND email=%s
        AND state='approved' FOR UPDATE""",(name,email))
    row=cur.fetchone()
    if not row or _handle_history_reserved(cur,name) or _school_managed_handle_reserved(cur,name):
        raise HTTPException(409,"No eligible approval for this name and address.")
    cur.execute("SELECT 1 FROM verifyd_identities WHERE handle_lower=%s OR email_lower IN (%s,%s)",
                (name,email,"handle-only:"+hashlib.sha256(email.encode()).hexdigest()))
    if cur.fetchone():
        raise HTTPException(409,"Existing account or reservation. Contact support. No account was changed.")
    uid="vfyd_usr_"+uuid.uuid4().hex
    cur.execute("UPDATE vf_org_requests SET state='active',identity_id=%s WHERE id=%s",(uid,row["id"]))
    now=_now_iso()
    cur.execute("""INSERT INTO verifyd_identities(id,email_lower,handle,handle_lower,display_name,
      email_verified,organization_verified,verification_level,created_at,updated_at)
      VALUES(%s,%s,%s,%s,%s,true,true,'organization_verified',%s,%s)
      ON CONFLICT DO NOTHING RETURNING id""",(uid,email,name,name,name,now,now))
    if not cur.fetchone():
        raise HTTPException(409,"Account conflict. No change made.")
    cur.execute("INSERT INTO vf_org_log(request_id,action,name) VALUES(%s,'activate',%s)",(row["id"],name))
    return {"message":"Activated @"+name+". Sign in with your verified work email."}

@router.post("/submit")
def submit(data: Proof):
    name,email,key=contact(data)
    if not data.authorized:
        raise HTTPException(422,"Adult representative authorization required.")
    if data.purpose=="apply":
        for field in ("organization","representative","role","website","phone","jurisdiction","evidence"):
            if not getattr(data,field).strip():
                raise HTTPException(422,"Complete the organization details and evidence.")
        try:
            url=urlsplit(data.website)
            host=(url.hostname or "").removeprefix("www.")
        except ValueError:
            raise HTTPException(422,"Invalid website.")
        domain=email.split("@")[1]
        if url.scheme!="https" or "." not in host or url.username or not (
                domain==host or domain.endswith("."+host) or host.endswith("."+domain)):
            raise HTTPException(422,"Use the official HTTPS website and matching work email domain.")
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("""UPDATE verifyd_handle_challenges SET attempts=attempts+1 WHERE owner_key=%s
          AND action=%s AND handle_lower=%s AND attempts<5 AND sent_at>now()-interval '10 minutes'
          RETURNING digest""",(key,"org-"+data.purpose,name))
        challenge=cur.fetchone()
        valid=bool(challenge and matches_otp(challenge["digest"],data.code))
        if valid:
            cur.execute("DELETE FROM verifyd_handle_challenges WHERE owner_key=%s",(key,))
            if data.purpose=="activate":
                return activate(cur,name,email)
            rid=uuid.uuid4().hex
            evidence=data.model_dump_json(exclude={"handle","email","purpose","code","authorized"})
            cur.execute("""INSERT INTO vf_org_requests(id,name,email,evidence)
               VALUES(%s,%s,%s,%s::jsonb) ON CONFLICT DO NOTHING RETURNING id""",(rid,name,email,evidence))
            if not cur.fetchone():
                return {"message":"An application is already open. Contact support for status."}
    if not valid:
        raise HTTPException(400,"Invalid or expired code.")
    sent=notify(rid)
    return {"message":"Application saved. Reference "+rid+(". Sent for review." if sent else
        ". Email notice pending. Contact support with your reference.")}

@router.get("/cases",dependencies=[Depends(owner)])
def cases():
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("SELECT id,name,email,evidence,state,notified FROM vf_org_requests ORDER BY created DESC")
        rows=cur.fetchall()
        cur.execute("""SELECT handle_lower FROM verifyd_identities WHERE vf_is_protected(handle_lower)
          AND NOT organization_verified ORDER BY handle_lower""")
        return JSONResponse({"cases":[dict(r) for r in rows],"audit":[r["handle_lower"] for r in cur.fetchall()]},
                            headers={"Cache-Control":"no-store"})

class Decision(BaseModel):
    action: Literal["approve","reject","information","revoke","reserve","notify"]
    target: str = Field(pattern=r"^[a-z0-9_]{3,32}$")

@router.post("/decision",dependencies=[Depends(owner)])
def decide(data: Decision):
    action,rid=data.action,data.target
    with get_db() as conn:
        cur=conn.cursor()
        if action=="reserve":
            from trust_voice_identity import _validate_handle
            name=_validate_handle(rid)[1]
            cur.execute("INSERT INTO vf_org_names VALUES(%s) ON CONFLICT DO NOTHING",(name,))
            cur.execute("INSERT INTO vf_org_log(action,name) VALUES('reserve',%s)",(name,))
            return {"message":"Reserved. Existing accounts unchanged."}
        cur.execute("SELECT * FROM vf_org_requests WHERE id=%s FOR UPDATE",(rid,))
        row=cur.fetchone()
        if not row:
            raise HTTPException(404,"Unknown request.")
        name=row["name"]
        if action=="notify":
            if row["notified"] or row["state"]!="pending":
                raise HTTPException(409,"No outstanding notice.")
        elif action=="revoke":
            if row["state"] not in ("active","approved"):
                raise HTTPException(409,"No active authorization.")
            cur.execute("""UPDATE verifyd_identities SET organization_verified=false,
              verification_level='email_verified' WHERE id=%s AND handle_lower=%s""",(row["identity_id"],name))
        elif row["state"]!="pending":
            raise HTTPException(409,"Already decided.")
        if action=="approve":
            from trust_voice_identity import _validate_handle, _school_managed_handle_reserved, _handle_history_reserved
            _validate_handle(name)
            if _school_managed_handle_reserved(cur,name) or _handle_history_reserved(cur,name):
                raise HTTPException(409,"Protected by another reservation.")
            cur.execute("SELECT 1 FROM verifyd_identities WHERE handle_lower=%s OR email_lower=%s",(name,row["email"]))
            if cur.fetchone():
                raise HTTPException(409,"Existing identity requires separate review.")
            cur.execute("SELECT 1 FROM vf_org_requests WHERE name=%s AND state IN ('active','approved')",(name,))
            if cur.fetchone():
                raise HTTPException(409,"An approval exists.")
            cur.execute("INSERT INTO vf_org_names VALUES(%s) ON CONFLICT DO NOTHING",(name,))
        if action!="notify":
            state={"approve":"approved","reject":"rejected","information":"information","revoke":"revoked"}[action]
            cur.execute("UPDATE vf_org_requests SET state=%s,reviewed=now() WHERE id=%s",(state,rid))
            cur.execute("INSERT INTO vf_org_log(request_id,action,name) VALUES(%s,%s,%s)",(rid,action,name))
    if action=="notify":
        return {"message":"Notice accepted." if notify(rid) else "Notice still pending."}
    note={"approve":f'Approved. <a href="{URL}?handle={name}&activate=1">Activate with a new work-email code</a>.',
          "reject":"Application declined.","information":"Additional evidence required. Contact support@vfvid.com with your reference and submit updated evidence.",
          "revoke":"Organization authorization revoked."}[action]
    sent=_send({"from":"VeriFYD <noreply@vfvid.com>","to":[row["email"]],
        "subject":"VeriFYD handle decision","html":f"<p>Request {rid} for @{name}. {note}</p>"})
    return {"message":"Decision saved. "+("Email accepted." if sent else "Applicant notice failed.")}

@router.get("",response_class=HTMLResponse,include_in_schema=False)
def page():
    return HTMLResponse(Path(__file__).with_name("protected_handles.html").read_text(encoding="utf8"),
       headers={"Cache-Control":"no-store","Referrer-Policy":"no-referrer",
       "Content-Security-Policy":"default-src 'none'; script-src 'self'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"})

@router.get("/ui.js",include_in_schema=False)
def script():
    from fastapi.responses import Response
    return Response(Path(__file__).with_name("protected_handles.js").read_text(encoding="utf8"),
                    media_type="application/javascript",headers={"X-Content-Type-Options":"nosniff"})
,'','g')
        FROM variants
      ), keys AS (
        SELECT vf_org_key(s) AS k FROM stripped UNION
        SELECT vf_org_key(btrim(s,'0123456789')) FROM stripped
      )
      SELECT k FROM keys UNION SELECT regexp_replace(k,
          '^(official|real|the)|(official|support|helpdesk|help|service|customerservice|care|admin|team|verified|gov|llc|inc|corp|usa)    CREATE OR REPLACE FUNCTION vf_protect_name() RETURNS trigger LANGUAGE plpgsql AS $$
    BEGIN
      IF TG_OP='UPDATE' AND NEW.handle_lower=OLD.handle_lower
         AND lower(NEW.handle)=OLD.handle_lower AND NEW.email_lower=OLD.email_lower
         AND NOT (OLD.status='handle_only' AND NEW.status='active') THEN RETURN NEW; END IF;
      IF lower(NEW.handle)<>NEW.handle_lower THEN
        RAISE EXCEPTION 'Inconsistent handle' USING ERRCODE='23514';
      END IF;
      IF vf_is_protected(NEW.handle_lower) AND NOT EXISTS(
        SELECT FROM vf_org_requests WHERE name=NEW.handle_lower AND email=NEW.email_lower
        AND identity_id=NEW.id AND state='active' AND NEW.email_verified
      ) THEN RAISE EXCEPTION 'Organization approval required' USING ERRCODE='23514'; END IF;
      RETURN NEW;
    END $$;
    DO $$ BEGIN
      IF NOT EXISTS(SELECT FROM pg_trigger WHERE tgname='vf_protect_name_trigger'
        AND tgrelid='verifyd_identities'::regclass) THEN
        CREATE TRIGGER vf_protect_name_trigger BEFORE INSERT OR UPDATE OF handle,handle_lower,email_lower,status
        ON verifyd_identities FOR EACH ROW EXECUTE FUNCTION vf_protect_name();
      END IF;
    END $$;
    """)
    cur.execute("INSERT INTO vf_org_names SELECT unnest(%s::text[]) ON CONFLICT DO NOTHING",(SEEDS,))

def protected(cur,name):
    cur.execute("SELECT vf_is_protected(%s) AS protected",(name,))
    return cur.fetchone()["protected"]

def referral(name):
    link = URL + "?handle=" + name
    return dict(error="organization_review_required", application_url=link,
                message="Reserved for an authorized organization. Apply at " + link)

def guard(name):
    from trust_voice_identity import _ensure_identity_schema
    _ensure_identity_schema()
    with get_db() as conn:
        if protected(conn.cursor(),name):
            raise HTTPException(409,referral(name))

def admin_key(x_verifyd_admin_key: str = Header(default="",alias="X-VeriFYD-Admin-Key")):
    _require_admin(x_verifyd_admin_key)

@router.post("/review-code",dependencies=[Depends(admin_key)])
def review_code():
    from trust_voice_handle_registration import _send_challenge
    return _send_challenge(SUPPORT,"org-review:owner","org-review","owner")

class ReviewCode(BaseModel):
    code: str = Field(pattern=r"^[0-9]{6}$")

@router.post("/review-session",dependencies=[Depends(admin_key)])
def review_session(data: ReviewCode):
    from trust_voice_handle_registration import _ensure_challenges
    _ensure_challenges()
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("""UPDATE verifyd_handle_challenges SET attempts=attempts+1 WHERE
            owner_key='org-review:owner' AND action='org-review' AND attempts<5
            AND sent_at>now()-interval '10 minutes' RETURNING digest""")
        challenge=cur.fetchone()
        if challenge and matches_otp(challenge["digest"],data.code):
            import secrets
            token=secrets.token_urlsafe(32)
            cur.execute("""UPDATE verifyd_handle_challenges SET action='org-session',digest=%s,
                sent_at=now() WHERE owner_key='org-review:owner'""",
                (hashlib.sha256(token.encode()).hexdigest(),))
            return JSONResponse({"token":token},headers={"Cache-Control":"no-store"})
    raise HTTPException(401,"Invalid or expired review code.")

def owner(admin=Depends(admin_key),session: str = Header(default="",alias="X-Review-Session")):
    if not session:
        raise HTTPException(401,"Review session required.")
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("""SELECT 1 FROM verifyd_handle_challenges WHERE owner_key='org-review:owner'
            AND action='org-session' AND digest=%s AND sent_at>now()-interval '10 minutes'""",
            (hashlib.sha256(session.encode()).hexdigest(),))
        if not cur.fetchone():
            raise HTTPException(401,"Review session expired. Request a new code.")

class Contact(BaseModel):
    handle: str = Field(max_length=25)
    email: str = Field(max_length=254)
    purpose: Literal["apply","activate"]

class Proof(Contact):
    code: str = Field(pattern=r"^[0-9]{6}$")
    authorized: StrictBool
    organization: str = Field(default="",max_length=140)
    category: Literal["Business","Government","Education","Healthcare","Nonprofit","Other"]="Business"
    representative: str = Field(default="",max_length=120)
    role: str = Field(default="",max_length=100)
    website: str = Field(default="",max_length=250)
    phone: str = Field(default="",max_length=40)
    jurisdiction: str = Field(default="",max_length=100)
    registration: str = Field(default="",max_length=120)
    evidence: str = Field(default="",max_length=2500)

def contact(data):
    from trust_voice_identity import _require_enabled,_validate_handle
    from trust_voice_handle_registration import _ensure_challenges
    _require_enabled()
    name = _validate_handle(data.handle)[1]
    email = data.email.strip().lower()
    if not is_valid_email(email) or not re.fullmatch(r"[a-z0-9._%+-]+@[a-z0-9.-]+",email):
        raise HTTPException(422,"Use a valid work address.")
    _ensure_challenges()
    from trust_voice_identity import _school_managed_handle_reserved, _handle_history_reserved
    with get_db() as conn:
        cur=conn.cursor()
        if _school_managed_handle_reserved(cur,name) or _handle_history_reserved(cur,name):
            raise HTTPException(409,"This handle is unavailable.")
        if data.purpose=="activate":
            cur.execute("SELECT 1 FROM vf_org_requests WHERE name=%s AND email=%s AND state='approved'",(name,email))
            if not cur.fetchone():
                raise HTTPException(409,"Check the approval email and handle.")
    return name,email,"org:"+hashlib.sha256(email.encode()).hexdigest()

@router.post("/code")
def code(data: Contact):
    from trust_voice_handle_registration import _send_challenge
    name,email,key=contact(data)
    return _send_challenge(email,key,"org-"+data.purpose,name)

def notify(rid):
    # No applicant-controlled text, evidence or credentials in review mail.
    accepted=_send({"from":"VeriFYD <noreply@vfvid.com>","to":[SUPPORT],
        "subject":"VeriFYD organization review "+rid,
        "html":f'<p>New verified-email application. Case {rid}.</p><a href="{URL}?review={rid}">Review with administrator credentials</a>'})
    if accepted:
        with get_db() as conn:
            conn.cursor().execute("UPDATE vf_org_requests SET notified=true WHERE id=%s",(rid,))
    return bool(accepted)

def activate(cur,name,email):
    from trust_voice_identity import _now_iso,_handle_history_reserved,_school_managed_handle_reserved
    cur.execute("""SELECT id FROM vf_org_requests WHERE name=%s AND email=%s
        AND state='approved' FOR UPDATE""",(name,email))
    row=cur.fetchone()
    if not row or _handle_history_reserved(cur,name) or _school_managed_handle_reserved(cur,name):
        raise HTTPException(409,"No eligible approval for this name and address.")
    cur.execute("SELECT 1 FROM verifyd_identities WHERE handle_lower=%s OR email_lower IN (%s,%s)",
                (name,email,"handle-only:"+hashlib.sha256(email.encode()).hexdigest()))
    if cur.fetchone():
        raise HTTPException(409,"Existing account or reservation. Contact support. No account was changed.")
    uid="vfyd_usr_"+uuid.uuid4().hex
    cur.execute("UPDATE vf_org_requests SET state='active',identity_id=%s WHERE id=%s",(uid,row["id"]))
    now=_now_iso()
    cur.execute("""INSERT INTO verifyd_identities(id,email_lower,handle,handle_lower,display_name,
      email_verified,organization_verified,verification_level,created_at,updated_at)
      VALUES(%s,%s,%s,%s,%s,true,true,'organization_verified',%s,%s)
      ON CONFLICT DO NOTHING RETURNING id""",(uid,email,name,name,name,now,now))
    if not cur.fetchone():
        raise HTTPException(409,"Account conflict. No change made.")
    cur.execute("INSERT INTO vf_org_log(request_id,action,name) VALUES(%s,'activate',%s)",(row["id"],name))
    return {"message":"Activated @"+name+". Sign in with your verified work email."}

@router.post("/submit")
def submit(data: Proof):
    name,email,key=contact(data)
    if not data.authorized:
        raise HTTPException(422,"Adult representative authorization required.")
    if data.purpose=="apply":
        for field in ("organization","representative","role","website","phone","jurisdiction","evidence"):
            if not getattr(data,field).strip():
                raise HTTPException(422,"Complete the organization details and evidence.")
        try:
            url=urlsplit(data.website)
            host=(url.hostname or "").removeprefix("www.")
        except ValueError:
            raise HTTPException(422,"Invalid website.")
        domain=email.split("@")[1]
        if url.scheme!="https" or "." not in host or url.username or not (
                domain==host or domain.endswith("."+host) or host.endswith("."+domain)):
            raise HTTPException(422,"Use the official HTTPS website and matching work email domain.")
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("""UPDATE verifyd_handle_challenges SET attempts=attempts+1 WHERE owner_key=%s
          AND action=%s AND handle_lower=%s AND attempts<5 AND sent_at>now()-interval '10 minutes'
          RETURNING digest""",(key,"org-"+data.purpose,name))
        challenge=cur.fetchone()
        valid=bool(challenge and matches_otp(challenge["digest"],data.code))
        if valid:
            cur.execute("DELETE FROM verifyd_handle_challenges WHERE owner_key=%s",(key,))
            if data.purpose=="activate":
                return activate(cur,name,email)
            rid=uuid.uuid4().hex
            evidence=data.model_dump_json(exclude={"handle","email","purpose","code","authorized"})
            cur.execute("""INSERT INTO vf_org_requests(id,name,email,evidence)
               VALUES(%s,%s,%s,%s::jsonb) ON CONFLICT DO NOTHING RETURNING id""",(rid,name,email,evidence))
            if not cur.fetchone():
                return {"message":"An application is already open. Contact support for status."}
    if not valid:
        raise HTTPException(400,"Invalid or expired code.")
    sent=notify(rid)
    return {"message":"Application saved. Reference "+rid+(". Sent for review." if sent else
        ". Email notice pending. Contact support with your reference.")}

@router.get("/cases",dependencies=[Depends(owner)])
def cases():
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("SELECT id,name,email,evidence,state,notified FROM vf_org_requests ORDER BY created DESC")
        rows=cur.fetchall()
        cur.execute("""SELECT handle_lower FROM verifyd_identities WHERE vf_is_protected(handle_lower)
          AND NOT organization_verified ORDER BY handle_lower""")
        return JSONResponse({"cases":[dict(r) for r in rows],"audit":[r["handle_lower"] for r in cur.fetchall()]},
                            headers={"Cache-Control":"no-store"})

class Decision(BaseModel):
    action: Literal["approve","reject","information","revoke","reserve","notify"]
    target: str = Field(pattern=r"^[a-z0-9_]{3,32}$")

@router.post("/decision",dependencies=[Depends(owner)])
def decide(data: Decision):
    action,rid=data.action,data.target
    with get_db() as conn:
        cur=conn.cursor()
        if action=="reserve":
            from trust_voice_identity import _validate_handle
            name=_validate_handle(rid)[1]
            cur.execute("INSERT INTO vf_org_names VALUES(%s) ON CONFLICT DO NOTHING",(name,))
            cur.execute("INSERT INTO vf_org_log(action,name) VALUES('reserve',%s)",(name,))
            return {"message":"Reserved. Existing accounts unchanged."}
        cur.execute("SELECT * FROM vf_org_requests WHERE id=%s FOR UPDATE",(rid,))
        row=cur.fetchone()
        if not row:
            raise HTTPException(404,"Unknown request.")
        name=row["name"]
        if action=="notify":
            if row["notified"] or row["state"]!="pending":
                raise HTTPException(409,"No outstanding notice.")
        elif action=="revoke":
            if row["state"] not in ("active","approved"):
                raise HTTPException(409,"No active authorization.")
            cur.execute("""UPDATE verifyd_identities SET organization_verified=false,
              verification_level='email_verified' WHERE id=%s AND handle_lower=%s""",(row["identity_id"],name))
        elif row["state"]!="pending":
            raise HTTPException(409,"Already decided.")
        if action=="approve":
            from trust_voice_identity import _validate_handle, _school_managed_handle_reserved, _handle_history_reserved
            _validate_handle(name)
            if _school_managed_handle_reserved(cur,name) or _handle_history_reserved(cur,name):
                raise HTTPException(409,"Protected by another reservation.")
            cur.execute("SELECT 1 FROM verifyd_identities WHERE handle_lower=%s OR email_lower=%s",(name,row["email"]))
            if cur.fetchone():
                raise HTTPException(409,"Existing identity requires separate review.")
            cur.execute("SELECT 1 FROM vf_org_requests WHERE name=%s AND state IN ('active','approved')",(name,))
            if cur.fetchone():
                raise HTTPException(409,"An approval exists.")
            cur.execute("INSERT INTO vf_org_names VALUES(%s) ON CONFLICT DO NOTHING",(name,))
        if action!="notify":
            state={"approve":"approved","reject":"rejected","information":"information","revoke":"revoked"}[action]
            cur.execute("UPDATE vf_org_requests SET state=%s,reviewed=now() WHERE id=%s",(state,rid))
            cur.execute("INSERT INTO vf_org_log(request_id,action,name) VALUES(%s,%s,%s)",(rid,action,name))
    if action=="notify":
        return {"message":"Notice accepted." if notify(rid) else "Notice still pending."}
    note={"approve":f'Approved. <a href="{URL}?handle={name}&activate=1">Activate with a new work-email code</a>.',
          "reject":"Application declined.","information":"Additional evidence required. Contact support@vfvid.com with your reference and submit updated evidence.",
          "revoke":"Organization authorization revoked."}[action]
    sent=_send({"from":"VeriFYD <noreply@vfvid.com>","to":[row["email"]],
        "subject":"VeriFYD handle decision","html":f"<p>Request {rid} for @{name}. {note}</p>"})
    return {"message":"Decision saved. "+("Email accepted." if sent else "Applicant notice failed.")}

@router.get("",response_class=HTMLResponse,include_in_schema=False)
def page():
    return HTMLResponse(Path(__file__).with_name("protected_handles.html").read_text(encoding="utf8"),
       headers={"Cache-Control":"no-store","Referrer-Policy":"no-referrer",
       "Content-Security-Policy":"default-src 'none'; script-src 'self'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"})

@router.get("/ui.js",include_in_schema=False)
def script():
    from fastapi.responses import Response
    return Response(Path(__file__).with_name("protected_handles.js").read_text(encoding="utf8"),
                    media_type="application/javascript",headers={"X-Content-Type-Options":"nosniff"})
,'','g')
        FROM keys
    $;
    CREATE OR REPLACE FUNCTION vf_is_protected(n text) RETURNS boolean LANGUAGE sql STABLE AS $
      SELECT EXISTS(SELECT FROM vf_org_names WHERE vf_org_key(name) IN
        (SELECT * FROM vf_org_candidates_v2(n)))
    $;
    CREATE OR REPLACE FUNCTION vf_protect_name() RETURNS trigger LANGUAGE plpgsql AS $$
    BEGIN
      IF TG_OP='UPDATE' AND NEW.handle_lower=OLD.handle_lower
         AND lower(NEW.handle)=OLD.handle_lower AND NEW.email_lower=OLD.email_lower
         AND NOT (OLD.status='handle_only' AND NEW.status='active') THEN RETURN NEW; END IF;
      IF lower(NEW.handle)<>NEW.handle_lower THEN
        RAISE EXCEPTION 'Inconsistent handle' USING ERRCODE='23514';
      END IF;
      IF vf_is_protected(NEW.handle_lower) AND NOT EXISTS(
        SELECT FROM vf_org_requests WHERE name=NEW.handle_lower AND email=NEW.email_lower
        AND identity_id=NEW.id AND state='active' AND NEW.email_verified
      ) THEN RAISE EXCEPTION 'Organization approval required' USING ERRCODE='23514'; END IF;
      RETURN NEW;
    END $$;
    DO $$ BEGIN
      IF NOT EXISTS(SELECT FROM pg_trigger WHERE tgname='vf_protect_name_trigger'
        AND tgrelid='verifyd_identities'::regclass) THEN
        CREATE TRIGGER vf_protect_name_trigger BEFORE INSERT OR UPDATE OF handle,handle_lower,email_lower,status
        ON verifyd_identities FOR EACH ROW EXECUTE FUNCTION vf_protect_name();
      END IF;
    END $$;
    """)
    cur.execute("INSERT INTO vf_org_names SELECT unnest(%s::text[]) ON CONFLICT DO NOTHING",(SEEDS,))

def protected(cur,name):
    cur.execute("SELECT vf_is_protected(%s) AS protected",(name,))
    return cur.fetchone()["protected"]

def referral(name):
    link = URL + "?handle=" + name
    return dict(error="organization_review_required", application_url=link,
                message="Reserved for an authorized organization. Apply at " + link)

def guard(name):
    from trust_voice_identity import _ensure_identity_schema
    _ensure_identity_schema()
    with get_db() as conn:
        if protected(conn.cursor(),name):
            raise HTTPException(409,referral(name))

def admin_key(x_verifyd_admin_key: str = Header(default="",alias="X-VeriFYD-Admin-Key")):
    _require_admin(x_verifyd_admin_key)

@router.post("/review-code",dependencies=[Depends(admin_key)])
def review_code():
    from trust_voice_handle_registration import _send_challenge
    return _send_challenge(SUPPORT,"org-review:owner","org-review","owner")

class ReviewCode(BaseModel):
    code: str = Field(pattern=r"^[0-9]{6}$")

@router.post("/review-session",dependencies=[Depends(admin_key)])
def review_session(data: ReviewCode):
    from trust_voice_handle_registration import _ensure_challenges
    _ensure_challenges()
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("""UPDATE verifyd_handle_challenges SET attempts=attempts+1 WHERE
            owner_key='org-review:owner' AND action='org-review' AND attempts<5
            AND sent_at>now()-interval '10 minutes' RETURNING digest""")
        challenge=cur.fetchone()
        if challenge and matches_otp(challenge["digest"],data.code):
            import secrets
            token=secrets.token_urlsafe(32)
            cur.execute("""UPDATE verifyd_handle_challenges SET action='org-session',digest=%s,
                sent_at=now() WHERE owner_key='org-review:owner'""",
                (hashlib.sha256(token.encode()).hexdigest(),))
            return JSONResponse({"token":token},headers={"Cache-Control":"no-store"})
    raise HTTPException(401,"Invalid or expired review code.")

def owner(admin=Depends(admin_key),session: str = Header(default="",alias="X-Review-Session")):
    if not session:
        raise HTTPException(401,"Review session required.")
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("""SELECT 1 FROM verifyd_handle_challenges WHERE owner_key='org-review:owner'
            AND action='org-session' AND digest=%s AND sent_at>now()-interval '10 minutes'""",
            (hashlib.sha256(session.encode()).hexdigest(),))
        if not cur.fetchone():
            raise HTTPException(401,"Review session expired. Request a new code.")

class Contact(BaseModel):
    handle: str = Field(max_length=25)
    email: str = Field(max_length=254)
    purpose: Literal["apply","activate"]

class Proof(Contact):
    code: str = Field(pattern=r"^[0-9]{6}$")
    authorized: StrictBool
    organization: str = Field(default="",max_length=140)
    category: Literal["Business","Government","Education","Healthcare","Nonprofit","Other"]="Business"
    representative: str = Field(default="",max_length=120)
    role: str = Field(default="",max_length=100)
    website: str = Field(default="",max_length=250)
    phone: str = Field(default="",max_length=40)
    jurisdiction: str = Field(default="",max_length=100)
    registration: str = Field(default="",max_length=120)
    evidence: str = Field(default="",max_length=2500)

def contact(data):
    from trust_voice_identity import _require_enabled,_validate_handle
    from trust_voice_handle_registration import _ensure_challenges
    _require_enabled()
    name = _validate_handle(data.handle)[1]
    email = data.email.strip().lower()
    if not is_valid_email(email) or not re.fullmatch(r"[a-z0-9._%+-]+@[a-z0-9.-]+",email):
        raise HTTPException(422,"Use a valid work address.")
    _ensure_challenges()
    from trust_voice_identity import _school_managed_handle_reserved, _handle_history_reserved
    with get_db() as conn:
        cur=conn.cursor()
        if _school_managed_handle_reserved(cur,name) or _handle_history_reserved(cur,name):
            raise HTTPException(409,"This handle is unavailable.")
        if data.purpose=="activate":
            cur.execute("SELECT 1 FROM vf_org_requests WHERE name=%s AND email=%s AND state='approved'",(name,email))
            if not cur.fetchone():
                raise HTTPException(409,"Check the approval email and handle.")
    return name,email,"org:"+hashlib.sha256(email.encode()).hexdigest()

@router.post("/code")
def code(data: Contact):
    from trust_voice_handle_registration import _send_challenge
    name,email,key=contact(data)
    return _send_challenge(email,key,"org-"+data.purpose,name)

def notify(rid):
    # No applicant-controlled text, evidence or credentials in review mail.
    accepted=_send({"from":"VeriFYD <noreply@vfvid.com>","to":[SUPPORT],
        "subject":"VeriFYD organization review "+rid,
        "html":f'<p>New verified-email application. Case {rid}.</p><a href="{URL}?review={rid}">Review with administrator credentials</a>'})
    if accepted:
        with get_db() as conn:
            conn.cursor().execute("UPDATE vf_org_requests SET notified=true WHERE id=%s",(rid,))
    return bool(accepted)

def activate(cur,name,email):
    from trust_voice_identity import _now_iso,_handle_history_reserved,_school_managed_handle_reserved
    cur.execute("""SELECT id FROM vf_org_requests WHERE name=%s AND email=%s
        AND state='approved' FOR UPDATE""",(name,email))
    row=cur.fetchone()
    if not row or _handle_history_reserved(cur,name) or _school_managed_handle_reserved(cur,name):
        raise HTTPException(409,"No eligible approval for this name and address.")
    cur.execute("SELECT 1 FROM verifyd_identities WHERE handle_lower=%s OR email_lower IN (%s,%s)",
                (name,email,"handle-only:"+hashlib.sha256(email.encode()).hexdigest()))
    if cur.fetchone():
        raise HTTPException(409,"Existing account or reservation. Contact support. No account was changed.")
    uid="vfyd_usr_"+uuid.uuid4().hex
    cur.execute("UPDATE vf_org_requests SET state='active',identity_id=%s WHERE id=%s",(uid,row["id"]))
    now=_now_iso()
    cur.execute("""INSERT INTO verifyd_identities(id,email_lower,handle,handle_lower,display_name,
      email_verified,organization_verified,verification_level,created_at,updated_at)
      VALUES(%s,%s,%s,%s,%s,true,true,'organization_verified',%s,%s)
      ON CONFLICT DO NOTHING RETURNING id""",(uid,email,name,name,name,now,now))
    if not cur.fetchone():
        raise HTTPException(409,"Account conflict. No change made.")
    cur.execute("INSERT INTO vf_org_log(request_id,action,name) VALUES(%s,'activate',%s)",(row["id"],name))
    return {"message":"Activated @"+name+". Sign in with your verified work email."}

@router.post("/submit")
def submit(data: Proof):
    name,email,key=contact(data)
    if not data.authorized:
        raise HTTPException(422,"Adult representative authorization required.")
    if data.purpose=="apply":
        for field in ("organization","representative","role","website","phone","jurisdiction","evidence"):
            if not getattr(data,field).strip():
                raise HTTPException(422,"Complete the organization details and evidence.")
        try:
            url=urlsplit(data.website)
            host=(url.hostname or "").removeprefix("www.")
        except ValueError:
            raise HTTPException(422,"Invalid website.")
        domain=email.split("@")[1]
        if url.scheme!="https" or "." not in host or url.username or not (
                domain==host or domain.endswith("."+host) or host.endswith("."+domain)):
            raise HTTPException(422,"Use the official HTTPS website and matching work email domain.")
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("""UPDATE verifyd_handle_challenges SET attempts=attempts+1 WHERE owner_key=%s
          AND action=%s AND handle_lower=%s AND attempts<5 AND sent_at>now()-interval '10 minutes'
          RETURNING digest""",(key,"org-"+data.purpose,name))
        challenge=cur.fetchone()
        valid=bool(challenge and matches_otp(challenge["digest"],data.code))
        if valid:
            cur.execute("DELETE FROM verifyd_handle_challenges WHERE owner_key=%s",(key,))
            if data.purpose=="activate":
                return activate(cur,name,email)
            rid=uuid.uuid4().hex
            evidence=data.model_dump_json(exclude={"handle","email","purpose","code","authorized"})
            cur.execute("""INSERT INTO vf_org_requests(id,name,email,evidence)
               VALUES(%s,%s,%s,%s::jsonb) ON CONFLICT DO NOTHING RETURNING id""",(rid,name,email,evidence))
            if not cur.fetchone():
                return {"message":"An application is already open. Contact support for status."}
    if not valid:
        raise HTTPException(400,"Invalid or expired code.")
    sent=notify(rid)
    return {"message":"Application saved. Reference "+rid+(". Sent for review." if sent else
        ". Email notice pending. Contact support with your reference.")}

@router.get("/cases",dependencies=[Depends(owner)])
def cases():
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("SELECT id,name,email,evidence,state,notified FROM vf_org_requests ORDER BY created DESC")
        rows=cur.fetchall()
        cur.execute("""SELECT handle_lower FROM verifyd_identities WHERE vf_is_protected(handle_lower)
          AND NOT organization_verified ORDER BY handle_lower""")
        return JSONResponse({"cases":[dict(r) for r in rows],"audit":[r["handle_lower"] for r in cur.fetchall()]},
                            headers={"Cache-Control":"no-store"})

class Decision(BaseModel):
    action: Literal["approve","reject","information","revoke","reserve","notify"]
    target: str = Field(pattern=r"^[a-z0-9_]{3,32}$")

@router.post("/decision",dependencies=[Depends(owner)])
def decide(data: Decision):
    action,rid=data.action,data.target
    with get_db() as conn:
        cur=conn.cursor()
        if action=="reserve":
            from trust_voice_identity import _validate_handle
            name=_validate_handle(rid)[1]
            cur.execute("INSERT INTO vf_org_names VALUES(%s) ON CONFLICT DO NOTHING",(name,))
            cur.execute("INSERT INTO vf_org_log(action,name) VALUES('reserve',%s)",(name,))
            return {"message":"Reserved. Existing accounts unchanged."}
        cur.execute("SELECT * FROM vf_org_requests WHERE id=%s FOR UPDATE",(rid,))
        row=cur.fetchone()
        if not row:
            raise HTTPException(404,"Unknown request.")
        name=row["name"]
        if action=="notify":
            if row["notified"] or row["state"]!="pending":
                raise HTTPException(409,"No outstanding notice.")
        elif action=="revoke":
            if row["state"] not in ("active","approved"):
                raise HTTPException(409,"No active authorization.")
            cur.execute("""UPDATE verifyd_identities SET organization_verified=false,
              verification_level='email_verified' WHERE id=%s AND handle_lower=%s""",(row["identity_id"],name))
        elif row["state"]!="pending":
            raise HTTPException(409,"Already decided.")
        if action=="approve":
            from trust_voice_identity import _validate_handle, _school_managed_handle_reserved, _handle_history_reserved
            _validate_handle(name)
            if _school_managed_handle_reserved(cur,name) or _handle_history_reserved(cur,name):
                raise HTTPException(409,"Protected by another reservation.")
            cur.execute("SELECT 1 FROM verifyd_identities WHERE handle_lower=%s OR email_lower=%s",(name,row["email"]))
            if cur.fetchone():
                raise HTTPException(409,"Existing identity requires separate review.")
            cur.execute("SELECT 1 FROM vf_org_requests WHERE name=%s AND state IN ('active','approved')",(name,))
            if cur.fetchone():
                raise HTTPException(409,"An approval exists.")
            cur.execute("INSERT INTO vf_org_names VALUES(%s) ON CONFLICT DO NOTHING",(name,))
        if action!="notify":
            state={"approve":"approved","reject":"rejected","information":"information","revoke":"revoked"}[action]
            cur.execute("UPDATE vf_org_requests SET state=%s,reviewed=now() WHERE id=%s",(state,rid))
            cur.execute("INSERT INTO vf_org_log(request_id,action,name) VALUES(%s,%s,%s)",(rid,action,name))
    if action=="notify":
        return {"message":"Notice accepted." if notify(rid) else "Notice still pending."}
    note={"approve":f'Approved. <a href="{URL}?handle={name}&activate=1">Activate with a new work-email code</a>.',
          "reject":"Application declined.","information":"Additional evidence required. Contact support@vfvid.com with your reference and submit updated evidence.",
          "revoke":"Organization authorization revoked."}[action]
    sent=_send({"from":"VeriFYD <noreply@vfvid.com>","to":[row["email"]],
        "subject":"VeriFYD handle decision","html":f"<p>Request {rid} for @{name}. {note}</p>"})
    return {"message":"Decision saved. "+("Email accepted." if sent else "Applicant notice failed.")}

@router.get("",response_class=HTMLResponse,include_in_schema=False)
def page():
    return HTMLResponse(Path(__file__).with_name("protected_handles.html").read_text(encoding="utf8"),
       headers={"Cache-Control":"no-store","Referrer-Policy":"no-referrer",
       "Content-Security-Policy":"default-src 'none'; script-src 'self'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"})

@router.get("/ui.js",include_in_schema=False)
def script():
    from fastapi.responses import Response
    return Response(Path(__file__).with_name("protected_handles.js").read_text(encoding="utf8"),
                    media_type="application/javascript",headers={"X-Content-Type-Options":"nosniff"})
