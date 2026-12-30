"""Throttle by mailbox across all staff and guardian invitation codes."""
from fastapi import HTTPException


def check_invite_cooldown(cur, email):
    # The caller holds the invitation row lock. Serialize requests across
    # different invitations for one mailbox until create_otp has committed.
    cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))",
                ("school-invite-otp:" + email.lower().strip(),))
    cur.execute("""SELECT CEIL(EXTRACT(EPOCH FROM
                      (created_at::timestamptz + INTERVAL '60 seconds' - clock_timestamp())))
                      AS remaining
                   FROM email_otp WHERE email_lower=%s ORDER BY id DESC LIMIT 1""",
                (email.lower().strip(),))
    row = cur.fetchone()
    if row and row['remaining'] and row['remaining'] > 0:
        remaining = min(60, int(row['remaining']))
        raise HTTPException(429, headers={"Retry-After": str(remaining)},
                            detail={"error": "verification_code_recently_sent",
                                    "retry_after_seconds": remaining})
