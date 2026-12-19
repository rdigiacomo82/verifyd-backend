"""VERA public site guide, support intake, and opaque support-case tracking."""
from __future__ import annotations

import hashlib
import hmac
import os
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Literal

import requests
from fastapi import APIRouter, Header, HTTPException, Request
from pydantic import BaseModel, Field

from database import get_db

router = APIRouter(prefix="/vera", tags=["VERA Assistant"])
_schema_ready = False
_schema_lock = threading.Lock()
_rate_lock = threading.Lock()
_rate_buckets: dict[str, list[float]] = {}


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=1200)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=8)
    external_processing_consent: bool


class SupportRequest(BaseModel):
    email: str = Field(min_length=5, max_length=254)
    area: Literal["Website help", "Trust Voice", "VeriFYD Safety", "Account access", "Report a site issue"]
    summary: str = Field(min_length=8, max_length=1600)
    consent: bool
    honeypot: str = Field(default="", max_length=200)


class TicketStatusUpdate(BaseModel):
    status: Literal["open", "in_progress", "resolved"]


def _rate_limit(request: Request, action: str, limit: int, window: int = 60) -> None:
    client = request.client.host if request.client else "unknown"
    key = hashlib.sha256(f"{action}:{client}".encode()).hexdigest()
    now = time.monotonic()
    with _rate_lock:
        recent = [t for t in _rate_buckets.get(key, []) if now - t < window]
        if len(recent) >= limit:
            raise HTTPException(429, detail="Please wait a moment and try again.")
        recent.append(now)
        _rate_buckets[key] = recent
        if len(_rate_buckets) > 5000:
            for old_key in list(_rate_buckets)[:1000]:
                _rate_buckets.pop(old_key, None)


def _looks_like_direct_identifier(value: str) -> bool:
    if re.search(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", value, re.I):
        return True
    digits = re.sub(r"\D", "", value)
    if len(digits) >= 10:
        return True
    return bool(re.search(r"\b\d{3}-\d{2}-\d{4}\b", value))


def _ensure_schema() -> None:
    global _schema_ready
    if _schema_ready:
        return
    with _schema_lock:
        if _schema_ready:
            return
        with get_db() as conn:
            cur = conn.cursor()
            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_vera_support_cases (
                case_id TEXT PRIMARY KEY,
                contact_email TEXT NOT NULL,
                area TEXT NOT NULL,
                summary TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'open' CHECK(status IN ('open','in_progress','resolved','notification_failed')),
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )""")
            cur.execute("CREATE INDEX IF NOT EXISTS verifyd_vera_support_created ON verifyd_vera_support_cases(created_at DESC)")
            cur.execute("DELETE FROM verifyd_vera_support_cases WHERE status='resolved' AND created_at < NOW() - INTERVAL '180 days'")
        _schema_ready = True


def _openai_key() -> str:
    return os.getenv("OPENAI_API_KEY", "").strip()


def _school_safety_runtime_context() -> str:
    """Read only public feature flags; never inspect or return school/user records."""
    try:
        from trust_voice_school_safety_training import health as school_safety_health
        status = school_safety_health()
        keys = ("training_enabled", "live_emergency_delivery", "location_sharing", "emergency_services_connected")
        return "Current Safety service status: " + ", ".join(f"{key}={bool(status.get(key))}" for key in keys) + "."
    except Exception:
        return "Current Safety service status is unavailable; do not assume alerts are enabled or delivered."


@router.get("/health")
def vera_health():
    return {"assistant": "VERA", "chat_available": bool(_openai_key()),
            "support_email_available": bool(os.getenv("RESEND_API_KEY", "").strip()),
            "external_search": True}


@router.post("/chat")
def vera_chat(payload: ChatRequest, request: Request):
    _rate_limit(request, "chat", 20)
    if not payload.external_processing_consent:
        raise HTTPException(400, detail="Consent is required before VERA sends your question to its AI service.")
    api_key = _openai_key()
    if not api_key:
        raise HTTPException(503, detail="VERA chat is temporarily unavailable. Please contact support@vfvid.com.")
    messages = [m.model_dump() if hasattr(m, "model_dump") else m.dict() for m in payload.messages]
    for message in messages:
        if _looks_like_direct_identifier(message["content"]):
            raise HTTPException(400, detail="Please remove email addresses, phone numbers, and other identifying details before asking VERA.")

    product_manual = (
        "VeriFYD PRODUCT GUIDE (authoritative app behavior): "
        "Trust Voice is the communications app at /voice. Users create or sign into a Trust Voice ID with an email verification code; never request an email password or verification code. "
        "The /voice home includes Messages, My Trust Circle, call and video-call controls, Groups, Calendar, Community Board, VeriFYD Email, Circle Activities, My Progress, and Settings. "
        "Trust Circle members are found by exact VeriFYD @handle. Call privacy is managed in Settings. Microphone/camera permission is needed for the corresponding call feature; network conditions may route WebRTC through a relay. "
        "The main call control also provides a five-second hold for a Trust Circle distress alert; this is not a 911 call and does not guarantee receipt. Trust Voice includes a separate Text-to-911 option that prepares a native phone message; the person must review, manually send, and monitor it, and local Text-to-911 availability varies. "
        "Accessibility options include adaptive access for switch and eye-gaze users when configured on the device. Avoid promising a device-specific permission or locked-screen behavior; explain that OS settings and device support can affect it. "
        "VeriFYD Safety is at /Safety (lowercase /safety redirects there). It has school representative/Principal, family/guardian, student, and existing-account flows. School roles require authorization; a registration or invitation by itself does not grant school access. Guardians use school-issued invitations and acknowledge the assigned student; students use the school-approved account/device flow. "
        "Where enabled, the student alert flow is: hold the Safety control five seconds, choose a school-approved situation, review details, then hold SEND five seconds. A saved report ID means a record was stored; it does not prove that a guardian or staff device received or read a notification. Safety reports and private follow-up are reviewed in the authorized signed-in Safety app; VERA cannot read them. "
        "VERA’s support form sends a request to VeriFYD support and returns an opaque VERA case ID; the Track case tab checks that support case. This is separate from a Safety incident. "
        "Do not invent unavailable account controls, permissions, emergency routing, or notification guarantees. Use current product context before public web search; public search may be used for general outside information only, never for private incident details. "
    )
    instructions = (
        "You are VERA, VeriFYD's website guide for vfvid.com/voice and vfvid.com/safety. Give concise, numbered navigation steps when useful. "
        "Never claim to have accessed, changed, sent, or tracked a private account, alert, or incident. Never ask for student, child, guardian, health, account credential, or other sensitive personal information. "
        "VeriFYD does not automatically call, text, or dispatch 911. In immediate danger, tell the user to call 911 directly or use Text-to-911 where locally supported and follow their organization's emergency plan. Do not tell anyone to wait for VERA or the app. "
        "A saved incident record or provider acceptance is not proof of device delivery or human receipt. If uncertain about app behavior, say so and offer the support request tool. "
        + product_manual + _school_safety_runtime_context()
    )
    try:
        response = requests.post(
            "https://api.openai.com/v1/responses",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": os.getenv("VERA_MODEL", "gpt-4o-mini"),
                "instructions": instructions,
                "input": messages,
                "tools": [{"type": "web_search"}],
                "tool_choice": "auto",
                "max_output_tokens": 650,
                "store": False,
            },
            timeout=35,
        )
    except requests.RequestException as exc:
        raise HTTPException(503, detail="VERA could not reach its response service. Please try again.") from exc
    if response.status_code >= 400:
        # Do not return provider errors, account details, or credentials to the browser.
        raise HTTPException(503, detail="VERA could not respond right now. Please try again or contact support@vfvid.com.")
    try:
        data = response.json()
        answer_parts = []
        sources = []
        for item in data.get("output", []):
            if item.get("type") != "message":
                continue
            for part in item.get("content", []):
                if part.get("type") == "output_text" and part.get("text"):
                    answer_parts.append(part["text"])
                    for annotation in part.get("annotations", []):
                        citation = annotation.get("url_citation", annotation)
                        if annotation.get("type") == "url_citation" and citation.get("url", "").startswith("https://"):
                            source = {"url": citation["url"], "title": citation.get("title") or citation["url"]}
                            if source not in sources:
                                sources.append(source)
        answer = "\n\n".join(answer_parts).strip()
        if not answer:
            raise ValueError("empty answer")
        return {"answer": answer[:6000], "sources": sources[:6]}
    except (ValueError, TypeError, KeyError):
        raise HTTPException(503, detail="VERA returned an unreadable response. Please try again.")


def _resend_send(api_key: str, from_email: str, to: str, subject: str, text: str) -> bool:
    try:
        response = requests.post(
            "https://api.resend.com/emails",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={"from": from_email, "to": [to], "subject": subject, "text": text},
            timeout=20,
        )
        return 200 <= response.status_code < 300
    except requests.RequestException:
        return False


@router.post("/support")
def create_support_case(payload: SupportRequest, request: Request):
    _rate_limit(request, "support", 5, 3600)
    if payload.honeypot.strip():
        return {"ok": True, "case_id": "VERA-" + uuid.uuid4().hex[:12].upper(), "status": "open"}
    if not payload.consent:
        raise HTTPException(400, detail="Consent is required to send this support request.")
    email = payload.email.strip().lower()
    from linear_input_validation import legacy_dotted_email
    if not legacy_dotted_email(email):
        raise HTTPException(400, detail="Enter a valid reply email address.")
    if _looks_like_direct_identifier(payload.summary):
        raise HTTPException(400, detail="Please remove phone numbers, personal email addresses, or other identifying details. Do not send student information through VERA.")
    resend_key = os.getenv("RESEND_API_KEY", "").strip()
    if not resend_key:
        raise HTTPException(503, detail="Support request delivery is temporarily unavailable. Please email support@vfvid.com.")

    _ensure_schema()
    case_id = "VERA-" + uuid.uuid4().hex.upper()
    now = datetime.now(timezone.utc)
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""INSERT INTO verifyd_vera_support_cases(case_id,contact_email,area,summary,status,created_at,updated_at)
            VALUES(%s,%s,%s,%s,'open',%s,%s)""", (case_id, email, payload.area, payload.summary.strip(), now, now))

    from_email = os.getenv("VERA_FROM_EMAIL", "noreply@vfvid.com").strip()
    received = _resend_send(resend_key, from_email, "support@vfvid.com", f"VERA support case {case_id} · {payload.area}",
        f"Case: {case_id}\nArea: {payload.area}\nReply email: {email}\n\n{payload.summary.strip()}")
    receipt = _resend_send(resend_key, from_email, email, f"VeriFYD support request received · {case_id}",
        f"We received your support request ({case_id}). Current status: open. Keep this case ID to check status in VERA.\n\nPlease do not reply with student or sensitive personal information.")
    if not received:
        with get_db() as conn:
            cur = conn.cursor()
            cur.execute("UPDATE verifyd_vera_support_cases SET status='notification_failed',updated_at=NOW() WHERE case_id=%s", (case_id,))
        raise HTTPException(503, detail=f"Your case was recorded as {case_id}, but support email delivery needs attention. Please email support@vfvid.com and include this ID.")
    return {"ok": True, "case_id": case_id, "status": "open", "receipt_email_sent": receipt}


@router.get("/support/{case_id}")
def track_support_case(case_id: str, request: Request):
    _rate_limit(request, "track", 30)
    normalized = case_id.strip().upper()
    if not re.fullmatch(r"VERA-[A-F0-9]{32}", normalized):
        raise HTTPException(404, detail="No matching support case was found.")
    _ensure_schema()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("SELECT case_id,status,created_at FROM verifyd_vera_support_cases WHERE case_id=%s", (normalized,))
        row = cur.fetchone()
    if not row:
        raise HTTPException(404, detail="No matching support case was found.")
    status = row["status"]
    if status == "notification_failed":
        status = "open"
    return {"case_id": row["case_id"], "status": status, "created_at": row["created_at"].isoformat()}


@router.post("/support/{case_id}/status")
def update_support_case(case_id: str, payload: TicketStatusUpdate,
                        x_admin_key: str = Header(default="", alias="X-Admin-Key")):
    configured = os.getenv("ADMIN_KEY", "").strip()
    if not configured or not x_admin_key or not hmac.compare_digest(configured, x_admin_key.strip()):
        raise HTTPException(401, detail="Unauthorized.")
    normalized = case_id.strip().upper()
    if not re.fullmatch(r"VERA-[A-F0-9]{32}", normalized):
        raise HTTPException(404, detail="No matching support case was found.")
    _ensure_schema()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("UPDATE verifyd_vera_support_cases SET status=%s,updated_at=NOW() WHERE case_id=%s RETURNING case_id,status",
                    (payload.status, normalized))
        row = cur.fetchone()
    if not row:
        raise HTTPException(404, detail="No matching support case was found.")
    return {"case_id": row["case_id"], "status": row["status"]}
