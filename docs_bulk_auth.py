"""Purpose-bound, single-use email challenge for the Docs bulk ZIP pilot."""
import os
from fastapi import HTTPException
from database import get_db, is_valid_email
from emailer import send_otp_email
from legacy_security import generate_otp, encode_otp, matches_otp

def require_enabled():
    if os.getenv("VERIFYD_DOCS_BULK_ENABLED","").strip().lower() not in {"1","true"}:
        raise HTTPException(404,detail="Docs bulk intake is not enabled.")

def normalize(email, *, pilot=True):
    email=email.strip().lower()
    if len(email)>254 or not is_valid_email(email):
        raise HTTPException(422,detail="Enter a valid email address.")
    if pilot and os.getenv("VERIFYD_DOCS_BULK_PILOT_ONLY","").strip().lower() in {"1","true"}:
        allowed={v.strip().lower() for v in os.getenv("VERIFYD_DOCS_BULK_PILOT_EMAILS","").split(",") if v.strip()}
        if email not in allowed:
            raise HTTPException(403,detail="Bulk intake is restricted to approved test accounts.")
    return email

def setup(cur):
    cur.execute("SELECT pg_advisory_xact_lock(hashtext('verifyd_docs_bulk_otp_schema_v1'))")
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_docs_bulk_challenges (
        email TEXT PRIMARY KEY, digest TEXT NOT NULL, sent_at TIMESTAMPTZ NOT NULL,
        attempts INT NOT NULL DEFAULT 0, consumed BOOLEAN NOT NULL DEFAULT FALSE)""")

def request_code(email, *, pilot=True):
    if pilot: require_enabled()
    email=normalize(email,pilot=pilot)
    code=generate_otp()
    with get_db() as conn:
        cur=conn.cursor()
        setup(cur)
        cur.execute("DELETE FROM verifyd_docs_bulk_challenges WHERE sent_at < NOW()-interval '1 day'")
        cur.execute("""INSERT INTO verifyd_docs_bulk_challenges(email,digest,sent_at)
            VALUES(%s,%s,NOW()) ON CONFLICT(email) DO UPDATE SET
            digest=EXCLUDED.digest,sent_at=NOW(),attempts=0,consumed=FALSE
            WHERE verifyd_docs_bulk_challenges.sent_at < NOW()-interval '1 minute'
            RETURNING email""",(email,encode_otp(code)))
        if not cur.fetchone():
            raise HTTPException(429,detail="Wait one minute before requesting another code.")
    if not send_otp_email(email,code):
        raise HTTPException(503,detail="Email delivery unavailable. Retry in one minute.")
    return {"sent":True,"expires_minutes":10}

def consume_code(email,code, *, pilot=True):
    if pilot: require_enabled()
    email=normalize(email,pilot=pilot)
    if len(code)!=6 or not code.isascii() or not code.isdigit():
        raise HTTPException(400,detail="Enter the six-digit verification code.")
    valid=False
    with get_db() as conn:
        cur=conn.cursor()
        setup(cur)
        cur.execute("""UPDATE verifyd_docs_bulk_challenges SET attempts=attempts+1
            WHERE email=%s AND NOT consumed AND attempts<5
            AND sent_at>NOW()-interval '10 minutes' RETURNING digest""",(email,))
        row=cur.fetchone()
        if row and matches_otp(row["digest"],code):
            cur.execute("UPDATE verifyd_docs_bulk_challenges SET consumed=TRUE WHERE email=%s",(email,))
            valid=True
    if not valid:
        raise HTTPException(403,detail="Invalid, expired or used code. Request a fresh code if needed.")
    return email

# Job-scoped proof issued only after successful upload OTP. Store a digest, not the token.
import hashlib
import secrets
import hmac
import re

def is_docs_job(job_id):
    return str(job_id).lower().startswith("docs-")

def create_access(job_id, email=None, filename='', case_number=''):
    token=secrets.token_urlsafe(32)
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("SELECT pg_advisory_xact_lock(hashtext('verifyd_docs_bulk_access_schema_v1'))")
        cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_docs_bulk_access (
            job_id TEXT PRIMARY KEY, token_digest TEXT NOT NULL,
            expires_at TIMESTAMPTZ NOT NULL)""")
        cur.execute("ALTER TABLE verifyd_docs_bulk_access ADD COLUMN IF NOT EXISTS owner_email TEXT")
        cur.execute("ALTER TABLE verifyd_docs_bulk_access ADD COLUMN IF NOT EXISTS recover_until TIMESTAMPTZ")
        cur.execute("ALTER TABLE verifyd_docs_bulk_access ADD COLUMN IF NOT EXISTS filename TEXT NOT NULL DEFAULT ''")
        cur.execute("ALTER TABLE verifyd_docs_bulk_access ADD COLUMN IF NOT EXISTS case_number TEXT NOT NULL DEFAULT ''")
        cur.execute("ALTER TABLE verifyd_docs_bulk_access ADD COLUMN IF NOT EXISTS submitted_at TIMESTAMPTZ NOT NULL DEFAULT NOW()")
        cur.execute("""INSERT INTO verifyd_docs_bulk_access
            (job_id,token_digest,expires_at,owner_email,recover_until,filename,case_number)
            VALUES (%s,%s,NOW()+interval '24 hours',%s,NOW()+interval '6 days',%s,%s)""",
            (job_id,hashlib.sha256(token.encode()).hexdigest(),normalize(email) if email else None,filename[:255],case_number[:200]))
    return token

def require_access(job_id, authorization):
    require_enabled()
    if not re.fullmatch(r"docs-[a-f0-9-]{36}",job_id) or not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(404,detail="Package not available.")
    token=authorization[7:]
    if not re.fullmatch(r"[A-Za-z0-9_-]{43}",token):
        raise HTTPException(404,detail="Package not available.")
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("SELECT to_regclass('public.verifyd_docs_bulk_access') AS present")
        if not cur.fetchone()["present"]:
            raise HTTPException(404,detail="Package not available.")
        cur.execute("SELECT token_digest FROM verifyd_docs_bulk_access WHERE job_id=%s AND expires_at>NOW()",(job_id,))
        row=cur.fetchone()
    if not row or not hmac.compare_digest(row["token_digest"],hashlib.sha256(token.encode()).hexdigest()):
        raise HTTPException(404,detail="Package not available.")


def recover_access(email, code, job_id):
    """Fresh mailbox proof and exact job binding; rotate the old credential."""
    email=consume_code(email,code)
    if not re.fullmatch(r"docs-[a-f0-9-]{36}",job_id):
        raise HTTPException(404,detail="Package not available.")
    token=secrets.token_urlsafe(32)
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("SELECT to_regclass('public.verifyd_docs_bulk_access') AS present")
        if not cur.fetchone()["present"]:
            raise HTTPException(404,detail="Package not available.")
        cur.execute("""UPDATE verifyd_docs_bulk_access
            SET token_digest=%s,expires_at=LEAST(recover_until,NOW()+interval '24 hours')
            WHERE job_id=%s AND owner_email=%s AND recover_until>NOW()
            RETURNING job_id""",(hashlib.sha256(token.encode()).hexdigest(),job_id,email))
        if not cur.fetchone():
            raise HTTPException(404,detail="Package not available.")
    return {"job_id":job_id,"access_token":token}


def my_packages(email, code="", authorization=""):
    """List only the verified mailbox\'s recoverable jobs; rotate job proofs."""
    email=authorize_submission(email,code,authorization)
    packages=[]
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("SELECT to_regclass('public.verifyd_docs_bulk_access') AS present")
        if not cur.fetchone()["present"]:
            return {"packages":[]}
        cur.execute("""SELECT job_id,filename,case_number,submitted_at,recover_until
            FROM verifyd_docs_bulk_access
            WHERE owner_email=%s AND recover_until>NOW()
            ORDER BY submitted_at DESC,job_id LIMIT 101 FOR UPDATE""",(email,))
        rows=cur.fetchall()
        for row in rows[:100]:
            token=secrets.token_urlsafe(32)
            cur.execute("""UPDATE verifyd_docs_bulk_access SET token_digest=%s,
                expires_at=LEAST(recover_until,NOW()+interval '24 hours')
                WHERE job_id=%s AND owner_email=%s""",
                (hashlib.sha256(token.encode()).hexdigest(),row["job_id"],email))
            packages.append({"job_id":row["job_id"],"filename":row["filename"],
                "case_number":row["case_number"],"submitted_at":str(row["submitted_at"]),
                "recover_until":str(row["recover_until"]),"access_token":token})
    return {"packages":packages,"has_more":len(rows)>100}


def session_login(email, code):
    """Only a consumed mailbox challenge can create a Docs session."""
    email=consume_code(email,code,pilot=False)
    from database import get_or_create_user
    get_or_create_user(email)
    token=secrets.token_urlsafe(32)
    digest=hashlib.sha256(token.encode()).hexdigest()
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("SELECT pg_advisory_xact_lock(hashtext('verifyd_docs_session_schema_v1'))")
        cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_docs_sessions (
            token_digest TEXT PRIMARY KEY, owner_email TEXT NOT NULL,
            expires_at TIMESTAMPTZ NOT NULL)""")
        cur.execute("DELETE FROM verifyd_docs_sessions WHERE expires_at<=NOW()")
        cur.execute("UPDATE users SET email_verified=1 WHERE email_lower=%s",(email,))
        cur.execute("INSERT INTO verifyd_docs_sessions VALUES (%s,%s,NOW()+interval '24 hours')",(digest,email))
    return {"email":email,"session_token":token,"expires_in":86400,"verified":True}

def session_owner(authorization):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401,detail="Sign in to VeriFYD Docs.")
    token=authorization[7:]
    if not re.fullmatch(r"[A-Za-z0-9_-]{43}",token):
        raise HTTPException(401,detail="Sign in to VeriFYD Docs.")
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("SELECT to_regclass('public.verifyd_docs_sessions') AS present")
        if not cur.fetchone()["present"]:
            raise HTTPException(401,detail="Sign in to VeriFYD Docs.")
        cur.execute("SELECT owner_email FROM verifyd_docs_sessions WHERE token_digest=%s AND expires_at>NOW()",
                    (hashlib.sha256(token.encode()).hexdigest(),))
        row=cur.fetchone()
    if not row:
        raise HTTPException(401,detail="Docs session expired. Sign in again.")
    return row["owner_email"]

def session_logout(authorization):
    owner=session_owner(authorization)
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("DELETE FROM verifyd_docs_sessions WHERE token_digest=%s AND owner_email=%s",
                    (hashlib.sha256(authorization[7:].encode()).hexdigest(),owner))
    return {"signed_out":True}

def authorize_submission(email, code="", authorization=""):
    require_enabled()
    if authorization:
        owner=session_owner(authorization)
        if email and normalize(email,pilot=False)!=owner:
            raise HTTPException(403,detail="Email does not match your signed-in Docs account.")
        return normalize(owner)
    return consume_code(email,code)


def document_history(authorization, before_id=None, limit=50):
    """Mailbox-authenticated history of individual document certificates.

    Legacy records are email-associated, not evidence of authorship or upload
    ownership. Private ZIP children are retrieved through their parent package.
    No storage keys, signed URLs, other user details or source bytes are returned.
    """
    owner=session_owner(authorization)
    limit=max(1,min(int(limit),100))
    from trust_desk import DOCUMENT_EXTENSIONS
    extensions=sorted(ext.lstrip(".") for ext in DOCUMENT_EXTENSIONS)
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("""SELECT id,cert_id,original_file,upload_time,label,
                  certified_document_sha256
            FROM certificates
            WHERE lower(trim(email))=%s
              AND cert_id NOT LIKE 'docs-%%' AND cert_id NOT LIKE 'docschild-%%'
              AND COALESCE(certified_document_sha256,'') <> ''
              AND lower(original_file) NOT LIKE 'trustmail:%%'
              AND lower(original_file) NOT LIKE 'http:%%'
              AND lower(original_file) NOT LIKE 'https:%%'
              AND lower(regexp_replace(original_file,'^.*\\.',''))=ANY(%s)
              AND (%s IS NULL OR id < %s)
            ORDER BY id DESC LIMIT %s""",
            (owner,extensions,before_id,before_id,limit+1))
        rows=cur.fetchall()
    return {"documents":[{"certificate_id":r["cert_id"],
        "filename":str(r["original_file"] or "").replace(chr(92),"/").rsplit("/",1)[-1],
        "certified_at":r["upload_time"],"result_label":r["label"],
        "certified_sha256":r["certified_document_sha256"],
        "record_scope":"email_associated"} for r in rows[:limit]],
        "next_before_id":rows[limit-1]["id"] if len(rows)>limit else None}


def reserve_zip_uses(job_id, email, units):
    """Atomically reserve the existing package + supported child usage cost.
    Repeated delivery of the same parent cannot charge twice.
    """
    from database import PLAN_LIMITS, FREE_USES, get_or_create_user
    from datetime import datetime, timezone
    if not re.fullmatch(r"docs-[a-f0-9-]{36}",job_id) or not 1<=units<=10001:
        raise ValueError("Invalid private ZIP reservation")
    email=normalize(email,pilot=False)
    get_or_create_user(email)
    now=datetime.now(timezone.utc)
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("SELECT pg_advisory_xact_lock(hashtext('verifyd_docs_quota_schema_v1'))")
        cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_docs_usage_reservations (
            job_id TEXT PRIMARY KEY, owner_email TEXT NOT NULL,
            units INTEGER NOT NULL CHECK(units>0), created_at TIMESTAMPTZ NOT NULL DEFAULT NOW())""")
        cur.execute("SELECT plan,period_uses,period_start FROM users WHERE email_lower=%s FOR UPDATE",(email,))
        user=cur.fetchone()
        if not user:
            raise RuntimeError("Docs usage account unavailable")
        cur.execute("SELECT owner_email,units FROM verifyd_docs_usage_reservations WHERE job_id=%s",(job_id,))
        old=cur.fetchone()
        if old:
            if old["owner_email"]!=email or old["units"]!=units:
                raise RuntimeError("Docs reservation mismatch")
            return {"reserved":True,"units":units}
        plan=user["plan"]
        used=user["period_uses"]
        period_start=user["period_start"]
        if plan!="free":
            try:
                start=datetime.fromisoformat(period_start)
                if start.tzinfo is None: start=start.replace(tzinfo=timezone.utc)
                if (now-start).days>=30:
                    used=0
                    period_start=now.isoformat()
            except (ValueError,TypeError):
                pass
        limit=PLAN_LIMITS.get(plan,FREE_USES)
        if used+units>limit:
            raise HTTPException(402,detail="ZIP requires more certification uses than remain on your plan.")
        cur.execute("""UPDATE users SET total_uses=total_uses+%s,period_uses=%s,
            period_start=%s,last_seen=%s WHERE email_lower=%s""",
            (units,used+units,period_start,now.isoformat(),email))
        cur.execute("INSERT INTO verifyd_docs_usage_reservations(job_id,owner_email,units) VALUES (%s,%s,%s)",
                    (job_id,email,units))
    return {"reserved":True,"units":units}
