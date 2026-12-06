"""Purpose-bound, single-use email challenge for the Docs bulk ZIP pilot."""
import os
from fastapi import HTTPException
from database import get_db, is_valid_email
from emailer import send_otp_email
from legacy_security import generate_otp, encode_otp, matches_otp

def require_enabled():
    if os.getenv("VERIFYD_DOCS_BULK_ENABLED","").strip().lower() not in {"1","true"}:
        raise HTTPException(404,detail="Docs bulk intake is not enabled.")

def normalize(email):
    email=email.strip().lower()
    if len(email)>254 or not is_valid_email(email):
        raise HTTPException(422,detail="Enter a valid email address.")
    return email

def setup(cur):
    cur.execute("SELECT pg_advisory_xact_lock(hashtext('verifyd_docs_bulk_otp_schema_v1'))")
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_docs_bulk_challenges (
        email TEXT PRIMARY KEY, digest TEXT NOT NULL, sent_at TIMESTAMPTZ NOT NULL,
        attempts INT NOT NULL DEFAULT 0, consumed BOOLEAN NOT NULL DEFAULT FALSE)""")

def request_code(email):
    require_enabled()
    email=normalize(email)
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

def consume_code(email,code):
    require_enabled()
    email=normalize(email)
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
