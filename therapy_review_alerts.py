"""Transactional, applicant-free Therapy dashboard reminders."""
import logging
import os

from database import get_db
from nova_alerts import _send  # Existing Resend transport, including provider idempotency.
from trust_voice_admin import dashboard_review_email

log = logging.getLogger(__name__)
_SUBJECT = "VeriFYD Therapy application awaiting review"
_TEXT = ("A new professional application is pending. Sign in to review it in VeriFYD Therapy."
         "\n\nhttps://vfvid.com/admin?section=therapy")


def schema(cur):
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_therapy_review_alerts (
        notice_id TEXT PRIMARY KEY REFERENCES verifyd_therapy_professional_notices(notice_id)
            ON DELETE CASCADE,
        submitted_at TIMESTAMPTZ NOT NULL,
        attempts INTEGER NOT NULL DEFAULT 0,
        first_attempt TIMESTAMPTZ,
        next_attempt TIMESTAMPTZ DEFAULT NOW(),
        provider_id TEXT,
        accepted_at TIMESTAMPTZ
    )""")
    cur.execute("""CREATE INDEX IF NOT EXISTS idx_therapy_review_alert_due
        ON verifyd_therapy_review_alerts(next_attempt) WHERE next_attempt IS NOT NULL""")


def enqueue(cur, identity_id, notice_id):
    """Use the submission transaction and its new notice. Never backfill old requests."""
    cur.execute("""INSERT INTO verifyd_therapy_review_alerts (notice_id,submitted_at)
        SELECT n.notice_id,a.submitted_at
        FROM verifyd_therapy_professional_notices n
        JOIN verifyd_therapy_professional_applications a ON a.identity_id=n.identity_id
        WHERE n.notice_id=%s AND n.identity_id=%s AND n.kind='submitted'
          AND a.status='pending' AND n.created_at>=a.submitted_at
        ON CONFLICT (notice_id) DO NOTHING""", (notice_id, identity_id))


def _claim():
    # Reserve one due item before any network I/O. A crashed worker leaves a
    # bounded retry with the same provider key, never an open database lock.
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""SELECT q.notice_id,q.attempts
            FROM verifyd_therapy_review_alerts q
            JOIN verifyd_therapy_professional_notices n ON n.notice_id=q.notice_id
            JOIN verifyd_therapy_professional_applications a ON a.identity_id=n.identity_id
            WHERE q.accepted_at IS NULL AND q.next_attempt<=NOW()
              AND (q.first_attempt IS NULL OR q.first_attempt>NOW()-INTERVAL '23 hours')
              AND a.status='pending' AND a.submitted_at=q.submitted_at
            ORDER BY q.next_attempt,q.notice_id LIMIT 1 FOR UPDATE OF q SKIP LOCKED""")
        row = cur.fetchone()
        if not row:
            return None
        delay = min(120, 2 ** min(row["attempts"], 7))
        cur.execute("""UPDATE verifyd_therapy_review_alerts
            SET attempts=attempts+1, first_attempt=COALESCE(first_attempt,NOW()),
                next_attempt=CASE WHEN attempts>=11 THEN NULL ELSE NOW()+%s*INTERVAL '1 minute' END
            WHERE notice_id=%s""", (delay, row["notice_id"]))
        return row["notice_id"]


def deliver():
    """Drain a small batch after commit or on dashboard access. Return accepted count."""
    if (os.getenv("VERIFYD_THERAPY_VALIDATOR_ENABLED", "").strip().lower()
            not in ("1", "true", "on", "yes") or not os.getenv("RESEND_API_KEY")
            or not os.getenv("VERIFYD_DASHBOARD_REVIEW_EMAIL", "").strip()):
        return 0
    accepted = 0
    for _ in range(4):
        try:
            notice_id = _claim()
            if notice_id is None:
                break
            receipt = _send(dashboard_review_email(), _SUBJECT, _TEXT, "therapy-review/" + notice_id)
            if not receipt:
                raise ValueError("Missing provider receipt")
            with get_db() as conn:
                conn.cursor().execute("""UPDATE verifyd_therapy_review_alerts
                    SET accepted_at=NOW(),provider_id=%s,next_attempt=NULL
                    WHERE notice_id=%s AND accepted_at IS NULL""", (receipt, notice_id))
            accepted += 1
        except Exception:
            # Provider and database exception messages may contain private data.
            log.warning("Therapy dashboard reminder could not be confirmed")
            break
    return accepted
