"""Opt-in registration certificates; no new login or directory privileges."""
import os
import secrets
import re
from fastapi import APIRouter, HTTPException, Response
from database import get_db

router = APIRouter(tags=["Handle certificates"])
REF = re.compile(r"^VFHD-[A-Za-z0-9_-]{43}$")

def enabled():
    return os.getenv("VERIFYD_HANDLE_CERTIFICATES_ENABLED", "").strip().lower() in {"1","true"}

def setup(cur):
    cur.execute("SELECT pg_advisory_xact_lock(hashtext('verifyd_handle_certificates_schema_v1'))")
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_handle_certificates (
        identity_id TEXT PRIMARY KEY REFERENCES verifyd_identities(id) ON DELETE CASCADE,
        reference TEXT NOT NULL UNIQUE,
        handle_lower TEXT NOT NULL,
        registered_at TEXT NOT NULL,
        issued_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )""")

def public_record(row):
    return {"reference":row["reference"],"handle":"@"+row["handle_lower"],
            "registered_at":row["registered_at"],"issued_at":str(row["issued_at"]),
            "status":"active","issuer":"Data by Design LLC",
            "scope":"VeriFYD Handle registration only"}

def issue(cur, identity_id):
    if not enabled():
        return None
    cur.execute("""SELECT id,handle_lower,created_at,status,email_verified
        FROM verifyd_identities WHERE id=%s FOR UPDATE""",(identity_id,))
    row=cur.fetchone()
    if not row or not (row["status"]=="handle_only" or
                      (row["status"]=="active" and row["email_verified"])):
        raise HTTPException(403,detail={"error":"certificate_ineligible"})
    setup(cur)
    cur.execute("""INSERT INTO verifyd_handle_certificates
        (identity_id,reference,handle_lower,registered_at)
        VALUES (%s,%s,%s,%s) ON CONFLICT(identity_id) DO NOTHING""",
        (identity_id,"VFHD-"+secrets.token_urlsafe(32),row["handle_lower"],str(row["created_at"])))
    cur.execute("""SELECT reference,handle_lower,registered_at,issued_at
        FROM verifyd_handle_certificates WHERE identity_id=%s AND handle_lower=%s""",
        (identity_id,row["handle_lower"]))
    cert=cur.fetchone()
    if not cert:
        raise HTTPException(409,detail={"error":"certificate_handle_changed"})
    return public_record(cert)

@router.get("/certificate/verify/{reference}")
def verify_certificate(reference: str, response: Response):
    response.headers["Cache-Control"]="no-store"
    if not enabled() or not REF.fullmatch(reference):
        raise HTTPException(404,detail={"error":"certificate_not_active"})
    with get_db() as conn:
        cur=conn.cursor()
        setup(cur)
        cur.execute("""SELECT c.reference,c.handle_lower,c.registered_at,c.issued_at
            FROM verifyd_handle_certificates c JOIN verifyd_identities i ON i.id=c.identity_id
            WHERE c.reference=%s AND c.handle_lower=i.handle_lower
            AND (i.status='handle_only' OR (i.status='active' AND i.email_verified=TRUE))""",(reference,))
        row=cur.fetchone()
        if not row:
            raise HTTPException(404,detail={"error":"certificate_not_active"})
        return public_record(row)
