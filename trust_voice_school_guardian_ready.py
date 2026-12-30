"""Post-approval receipts for new, independently authorized guardian links only."""

import hashlib
import json
import os
from urllib import request
import uuid

from fastapi import HTTPException

from database import get_db
from emailer import FROM_ADDRESS, FROM_NAME
from trust_voice_school_safety_consents import POLICY_VERSION, _school_accepted


def ensure_ready_schema(cur):
    # No backfill. An existing membership is never a reason to send a notice.
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_guardian_ready_notices (
        notice_id TEXT PRIMARY KEY,
        school_id TEXT NOT NULL REFERENCES verifyd_safety_training_schools(school_id),
        guardian_id TEXT NOT NULL REFERENCES verifyd_identities(id),
        student_ids TEXT[] NOT NULL,
        recipient_hash TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'queued'
            CHECK(status IN ('queued','sending','retry','accepted','failed','cancelled')),
        attempts INTEGER NOT NULL DEFAULT 0,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        available_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        provider_message_id TEXT
    )""")
    cur.execute("""CREATE INDEX IF NOT EXISTS safety_guardian_ready_due
        ON verifyd_safety_guardian_ready_notices(available_at)
        WHERE status IN ('queued','sending','retry')""")


def _fingerprint(school_id, address):
    return hashlib.sha256((school_id + ":" + address.strip().lower()).encode()).hexdigest()


def queue_approvals(cur, school_id, approvals):
    """Called inside the approval transaction, grouped for siblings."""
    recipients = {}
    for guardian_id, address, student_id in approvals:
        key = (guardian_id, _fingerprint(school_id, address))
        recipients.setdefault(key, set()).add(student_id)
    for (guardian_id, fingerprint), children in recipients.items():
        cur.execute("""INSERT INTO verifyd_safety_guardian_ready_notices
            (notice_id,school_id,guardian_id,student_ids,recipient_hash)
            VALUES(%s,%s,%s,%s,%s)""",
            ("ssready_" + uuid.uuid4().hex, school_id, guardian_id, sorted(children), fingerprint))
    return len(recipients)


def _recipient(cur, notice):
    from trust_voice_school_family_invitations import _enabled

    school_id = notice["school_id"]
    try:
        _enabled(school_id, cur)
    except HTTPException:
        return None
    if not _school_accepted(cur, school_id):
        return None
    # Check the current role, link, acknowledgment and verified mailbox.
    # The notice contains no child, school, credential or contact information.
    cur.execute("""SELECT g.email_lower
        FROM verifyd_safety_training_guardians t
        JOIN verifyd_identities g ON g.id=t.guardian_id AND g.email_verified AND g.status='active'
        JOIN verifyd_safety_training_members m ON m.school_id=t.school_id
          AND m.identity_id=t.guardian_id AND m.role='guardian'
        JOIN verifyd_safety_training_signoffs x ON x.school_id=t.school_id
          AND x.actor_id=t.guardian_id AND x.kind='guardian' AND x.subject_id=t.child_id
          AND x.revoked_at IS NULL AND x.policy_version=%s
        WHERE t.school_id=%s AND t.guardian_id=%s AND t.child_id=ANY(%s) LIMIT 1""",
        (POLICY_VERSION, school_id, notice["guardian_id"], notice["student_ids"]))
    row = cur.fetchone()
    if row and row["email_lower"] and _fingerprint(school_id, row["email_lower"]) == notice["recipient_hash"]:
        return row["email_lower"]
    return None


def _deliver(notice_id, address):
    key = os.getenv("RESEND_API_KEY", "").strip()
    if not key:
        return None
    payload = {
        "from": f"{FROM_NAME} <{FROM_ADDRESS}>", "to": [address],
        "subject": "VeriFYD Safety — guardian access approved",
        "text": ("Your school approved your guardian access. Sign in at https://vfvid.com/Safety "
                 "using this verified email and open your family dashboard.\n\n"
                 "Students use Student sign-in separately, if their school enabled it. "
                 "Contact the school if you need help or did not request access. "
                 "Approval does not enable emergency delivery."),
    }
    req = request.Request("https://api.resend.com/emails", method="POST",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json",
                 "User-Agent": "VeriFYD-Safety-Transactional/1.0",
                 "Idempotency-Key": "verifyd-safety-ready-" + notice_id})
    try:
        with request.urlopen(req, timeout=8) as response:
            if 200 <= response.status < 300:
                return json.loads(response.read(4096).decode("utf-8")).get("id")
    except Exception:
        # Provider exceptions can contain recipient data.
        return None


def dispatch_ready_once(limit=5):
    """Use the existing school worker with a bounded retry window."""
    counts = {"accepted": 0, "retry": 0, "failed": 0, "cancelled": 0}
    for _ in range(max(0, min(limit, 10))):
        with get_db() as conn:
            cur = conn.cursor()
            cur.execute("""SELECT *,created_at<NOW()-INTERVAL '23 hours' AS expired
                FROM verifyd_safety_guardian_ready_notices
                WHERE status IN ('queued','retry','sending') AND available_at<=NOW()
                ORDER BY available_at LIMIT 1 FOR UPDATE SKIP LOCKED""")
            notice = cur.fetchone()
            if not notice:
                break
            notice_id = notice["notice_id"]
            attempt = notice["attempts"] + 1
            address = _recipient(cur, notice)
            if not address or notice["expired"] or attempt > 4:
                state = "cancelled" if not address else "failed"
                cur.execute("""UPDATE verifyd_safety_guardian_ready_notices SET status=%s
                    WHERE notice_id=%s""", (state, notice_id))
                counts[state] += 1
                continue
            cur.execute("""UPDATE verifyd_safety_guardian_ready_notices
                SET status='sending',attempts=%s,available_at=NOW()+INTERVAL '10 minutes'
                WHERE notice_id=%s""", (attempt, notice_id))
        provider_id = _deliver(notice_id, address)
        state = "accepted" if provider_id else ("failed" if attempt >= 4 else "retry")
        with get_db() as conn:
            conn.cursor().execute("""UPDATE verifyd_safety_guardian_ready_notices
                SET status=%s,provider_message_id=%s,available_at=NOW()+%s*INTERVAL '1 minute'
                WHERE notice_id=%s AND status='sending' AND attempts=%s""",
                (state, provider_id, 2 ** (attempt - 1), notice_id, attempt))
        counts[state] += 1
    return counts
