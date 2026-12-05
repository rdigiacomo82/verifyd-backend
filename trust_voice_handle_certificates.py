"""Standalone certificate issuance, separate from persistent application login."""
import os
import re
import secrets
import io
from datetime import datetime, timezone
from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, Field
from database import get_db, is_valid_email, encode_otp, matches_otp
from emailer import send_otp_email
from trust_voice_identity import _ensure_identity_schema, _normalize_email

router = APIRouter(prefix="/trust-voice/registry/certificate", tags=["Handle certificates"])
REF = re.compile(r"^[A-Za-z0-9_-]{43}$")

def enabled():
    return os.getenv("VERIFYD_HANDLE_CERTIFICATES_ENABLED","").lower() in {"1","true","yes","on"}

def schema():
    if not enabled():
        raise HTTPException(404, detail={"error":"certificate_not_enabled"})
    _ensure_identity_schema()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("SELECT pg_advisory_xact_lock(hashtext('handle_certificate_schema'))")
        cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_handle_certificate_codes (
            email_lower TEXT PRIMARY KEY, code_hash TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), attempts INTEGER NOT NULL DEFAULT 0)""")
        cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_handle_certificates (
            identity_id TEXT PRIMARY KEY REFERENCES verifyd_identities(id) ON DELETE CASCADE,
            reference TEXT UNIQUE NOT NULL, issued_at TIMESTAMPTZ NOT NULL DEFAULT NOW())""")

class EmailRequest(BaseModel):
    email: str = Field(min_length=3,max_length=254)

class VerifyRequest(EmailRequest):
    code: str = Field(pattern=r"^[0-9]{6}$")

def email_value(value):
    email = _normalize_email(value)
    if not is_valid_email(email):
        raise HTTPException(400,detail={"error":"invalid_email"})
    return email

@router.post("/request-code")
def request_code(payload: EmailRequest):
    schema()
    email = email_value(payload.email)
    code = f"{secrets.randbelow(1000000):06d}"
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))",("handle-cert:"+email,))
        cur.execute("""DELETE FROM verifyd_handle_certificate_codes WHERE created_at < NOW()-INTERVAL '10 minutes'""")
        cur.execute("""SELECT 1 FROM verifyd_handle_certificate_codes WHERE email_lower=%s
          AND created_at > NOW()-INTERVAL '60 seconds'""",(email,))
        if cur.fetchone():
            raise HTTPException(429,detail={"error":"code_recently_sent"})
        cur.execute("""INSERT INTO verifyd_handle_certificate_codes(email_lower,code_hash)
          VALUES(%s,%s) ON CONFLICT(email_lower) DO UPDATE SET
          code_hash=EXCLUDED.code_hash,created_at=NOW(),attempts=0""",(email,encode_otp(code)))
    if not send_otp_email(email,code):
        raise HTTPException(503,detail={"error":"email_send_failed"})
    return {"ok":True,"expires_minutes":10}

def issue(payload):
    schema()
    email = email_value(payload.email)
    record=None
    verified=False
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))",("handle-cert:"+email,))
        cur.execute("""SELECT code_hash,attempts FROM verifyd_handle_certificate_codes
          WHERE email_lower=%s AND created_at>NOW()-INTERVAL '10 minutes' FOR UPDATE""",(email,))
        row=cur.fetchone()
        if row and row["attempts"]<5:
            cur.execute("UPDATE verifyd_handle_certificate_codes SET attempts=attempts+1 WHERE email_lower=%s",(email,))
            if matches_otp(row["code_hash"],payload.code):
                verified=True
                cur.execute("DELETE FROM verifyd_handle_certificate_codes WHERE email_lower=%s",(email,))
                cur.execute("""SELECT id,handle,created_at FROM verifyd_identities WHERE email_lower=%s
                  AND status='active' AND email_verified=TRUE FOR UPDATE""",(email,))
                owner=cur.fetchone()
                if owner:
                    cur.execute("""INSERT INTO verifyd_handle_certificates(identity_id,reference)
                      VALUES(%s,%s) ON CONFLICT(identity_id) DO NOTHING""",(owner["id"],secrets.token_urlsafe(32)))
                    cur.execute("SELECT reference FROM verifyd_handle_certificates WHERE identity_id=%s",(owner["id"],))
                    record={"handle":"@"+owner["handle"],"registered_at":owner["created_at"],"reference":cur.fetchone()["reference"]}
    if not verified:
        raise HTTPException(400,detail={"error":"invalid_verification_code"})
    if not record:
        raise HTTPException(404,detail={"error":"registration_not_found"})
    return record

def render_pdf(record):
    from reportlab.pdfgen import canvas
    from reportlab.lib.pagesizes import letter
    from reportlab.graphics.barcode.qr import QrCodeWidget
    from reportlab.graphics.shapes import Drawing
    from reportlab.graphics import renderPDF
    out=io.BytesIO()
    c=canvas.Canvas(out,pagesize=letter)
    c.setTitle("VeriFYD Handle Registration Certificate")
    c.setStrokeColorRGB(.72,.55,.24)
    c.setLineWidth(3)
    c.rect(30,30,552,732)
    c.setFillColorRGB(.06,.12,.23)
    c.setFont("Helvetica-Bold",27)
    c.drawCentredString(306,680,"VeriFYD")
    c.setFont("Helvetica-Bold",19)
    c.drawCentredString(306,630,"Handle Registration Certificate")
    c.setFont("Helvetica",12)
    c.drawCentredString(306,578,"This confirms registration of the following handle")
    c.setFont("Helvetica-Bold",28)
    c.drawCentredString(306,526,record["handle"])
    c.setFont("Helvetica",12)
    date=datetime.fromisoformat(record["registered_at"].replace("Z","+00:00")).date().isoformat()
    c.drawCentredString(306,480,"Original registration: "+date)
    c.drawCentredString(306,452,"Level 1: Email-verified registration")
    c.setFont("Helvetica",9)
    c.drawCentredString(306,414,"Certificate reference: "+record["reference"])
    url="https://verifyd-backend.onrender.com/trust-voice/registry/certificate/verify/"+record["reference"]
    qr=QrCodeWidget(url)
    x0,y0,x1,y1=qr.getBounds()
    d=Drawing(112,112,transform=[112/(x1-x0),0,0,112/(y1-y0),0,0])
    d.add(qr)
    renderPDF.draw(d,c,250,260)
    c.setFont("Helvetica",10)
    c.drawCentredString(306,235,"Scan to check current registry status.")
    c.drawCentredString(306,180,"Issued by Data by Design LLC")
    c.drawCentredString(306,155,"Not government identification or proof of legal identity.")
    c.drawCentredString(306,138,"Registration applies within VeriFYD and participating services.")
    c.showPage()
    c.save()
    return out.getvalue()

@router.post("/retrieve")
def retrieve(payload: VerifyRequest):
    record=issue(payload)
    return Response(render_pdf(record),media_type="application/pdf",headers={
        "Cache-Control":"no-store","Content-Disposition":'attachment; filename="VeriFYD-Handle-Certificate.pdf"'})

@router.get("/verify/{reference}")
def verify(reference: str):
    schema()
    if not REF.fullmatch(reference):
        raise HTTPException(404,detail={"error":"certificate_not_found"})
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("""SELECT i.handle,i.created_at FROM verifyd_handle_certificates c
          JOIN verifyd_identities i ON i.id=c.identity_id
          WHERE c.reference=%s AND i.status='active' AND i.email_verified=TRUE""",(reference,))
        row=cur.fetchone()
    if not row:
        raise HTTPException(404,detail={"error":"certificate_not_active"})
    return {"status":"active","handle":"@"+row["handle"],"registered_at":row["created_at"],
            "verification_level":"email_verified"}

@router.get("/health")
def health():
    return {"enabled":enabled(),"version":"0.1.0"}
