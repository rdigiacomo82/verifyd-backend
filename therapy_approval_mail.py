"""Confirm new approved Therapy applications without copying applicant data into the outbox."""
import logging
import os
import re

from database import get_db
from nova_alerts import _send
from therapy_screening import enabled

log = logging.getLogger(__name__)


def send_confirmation(email, key, *, test=False):
    """Shared provider transport. Test confirmations never create a decision or an outbox row."""
    if not enabled() or not os.getenv("RESEND_API_KEY"):
        raise RuntimeError("Therapy approval email unavailable")
    if not isinstance(email, str) or not re.fullmatch(r"[^\s@<>,;]+@[^\s@<>,;]+", email):
        raise ValueError("Invalid confirmation destination")
    if test:
        subject = "TEST — VeriFYD Therapy approval confirmation"
        message = ("TEST only. This is a sample approval confirmation. No access was granted. "
                   "No real application or account was changed.")
    else:
        subject = "Your VeriFYD Therapy application was approved"
        message = ("Your professional application for VeriFYD Therapy was approved for adult testing only. "
                   "Do not enter patient information or clinical records."
                   "\n\nSign in to view your status at https://vfvid.com/therapy")
    receipt = _send(email, subject, message, key)
    if not isinstance(receipt, str) or not receipt.strip():
        raise ValueError("Missing approval email receipt")
    return receipt


def schema(cur):
    if not enabled():
        return
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_therapy_approval_mail (
        notice_id TEXT PRIMARY KEY REFERENCES verifyd_therapy_professional_notices(notice_id)
            ON DELETE CASCADE,
        attempts INTEGER NOT NULL DEFAULT 0,
        first_attempt TIMESTAMPTZ,
        next_attempt TIMESTAMPTZ DEFAULT NOW(),
        accepted_at TIMESTAMPTZ,
        provider_id TEXT
    )""")
    cur.execute("""CREATE INDEX IF NOT EXISTS idx_therapy_approval_mail_due
        ON verifyd_therapy_approval_mail(next_attempt) WHERE next_attempt IS NOT NULL""")


def enqueue(cur, applicant_id, notice_id):
    """Only a new approval and its notice from this same transaction are eligible."""
    if not enabled():
        return False
    # PostgreSQL NOW() is constant throughout the decision transaction.
    cur.execute("""INSERT INTO verifyd_therapy_approval_mail (notice_id)
        SELECT n.notice_id FROM verifyd_therapy_professional_notices n
        JOIN verifyd_therapy_professional_applications a ON a.identity_id=n.identity_id
        JOIN verifyd_identities i ON i.id=n.identity_id
        WHERE n.identity_id=%s AND n.notice_id=%s AND n.kind='approved'
          AND n.created_at=NOW() AND a.reviewed_at=n.created_at AND a.status='approved'
          AND i.status='active' AND i.email_verified=TRUE
        ON CONFLICT (notice_id) DO NOTHING RETURNING notice_id""", (applicant_id, notice_id))
    return bool(cur.fetchone())


def _claim():
    # Re-read the current destination and eligibility for every attempt. Reserve
    # the next retry before network I/O so workers never hold locks during mail.
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""SELECT q.notice_id,q.attempts,i.email_lower
            FROM verifyd_therapy_approval_mail q
            JOIN verifyd_therapy_professional_notices n ON n.notice_id=q.notice_id
            JOIN verifyd_therapy_professional_applications a ON a.identity_id=n.identity_id
            JOIN verifyd_identities i ON i.id=n.identity_id
            WHERE q.accepted_at IS NULL AND q.next_attempt<=NOW()
              AND (q.first_attempt IS NULL OR q.first_attempt>NOW()-INTERVAL '23 hours')
              AND n.kind='approved' AND a.status='approved' AND a.reviewed_at=n.created_at
              AND i.status='active' AND i.email_verified=TRUE
              AND NOT EXISTS (
                  SELECT 1 FROM verifyd_therapy_screenings s
                  JOIN verifyd_therapy_clearances c ON c.id=s.clearance_id
                  WHERE s.identity_id=a.identity_id AND s.result='approved'
                    AND c.valid_through<=CURRENT_DATE)
            ORDER BY q.next_attempt,q.notice_id LIMIT 1 FOR UPDATE OF q SKIP LOCKED""")
        row = cur.fetchone()
        if not row:
            return None
        delay = min(120, 2 ** min(row["attempts"], 7))
        cur.execute("""UPDATE verifyd_therapy_approval_mail
            SET attempts=attempts+1, first_attempt=COALESCE(first_attempt,NOW()),
                next_attempt=CASE WHEN attempts>=11 THEN NULL ELSE NOW()+%s*INTERVAL '1 minute' END
            WHERE notice_id=%s""", (delay, row["notice_id"]))
        return row["notice_id"], row["email_lower"]


def deliver():
    """Run after commit and from the Therapy retry worker. Count provider acceptances."""
    if not enabled() or not os.getenv("RESEND_API_KEY"):
        return 0
    accepted = 0
    for _ in range(4):
        try:
            item = _claim()
            if item is None:
                break
            notice_id, email = item
            receipt = send_confirmation(email, "therapy-approval/" + notice_id)
            with get_db() as conn:
                conn.cursor().execute("""UPDATE verifyd_therapy_approval_mail
                    SET accepted_at=NOW(),provider_id=%s,next_attempt=NULL
                    WHERE notice_id=%s AND accepted_at IS NULL""", (receipt, notice_id))
            accepted += 1
        except Exception:
            # Provider errors may include private details and are never logged verbatim.
            log.warning("Therapy approval email acceptance unconfirmed")
            break
    return accepted
