"""Recent decision events for already authenticated, product-scoped review sessions."""
from datetime import timezone

import admin_review_trials as trials


# Use the existing decision logs so an activation, revocation or reapplication
# does not overwrite an earlier approval. Never return private review details.
_EVENTS = {
    "therapy": """
        SELECT i.handle AS handle, d.next_status AS status,
               d.recorded_at AS decided_at, FALSE AS is_test
        FROM verifyd_therapy_professional_decisions d
        JOIN verifyd_identities i ON i.id=d.applicant_id
        WHERE d.next_status IN ('approved','rejected','revoked','withdrawn')
    """,
    "handle": """
        SELECT name AS handle,
               CASE action WHEN 'approve' THEN 'approved' WHEN 'reject' THEN 'rejected'
                   WHEN 'information' THEN 'information' WHEN 'revoke' THEN 'revoked'
                   WHEN 'withdraw' THEN 'withdrawn'
               END AS status,
               event_at AS decided_at, FALSE AS is_test
        FROM vf_org_log
        WHERE request_id IS NOT NULL AND event_at IS NOT NULL AND name IS NOT NULL
          AND action IN ('approve','reject','information','revoke','withdraw')
    """,
}


def recent(cur, product):
    statement = _EVENTS[product]
    params = ()
    if trials.enabled():
        cur.execute("SELECT to_regclass('public.verifyd_dashboard_trials') AS installed")
        if cur.fetchone()["installed"]:
            statement += """
                UNION ALL
                SELECT %s AS handle, status, decided_at, TRUE AS is_test
                FROM verifyd_dashboard_trials
                WHERE product=%s AND status IN ('approved','rejected','information','withdrawn')
                  AND decided_at IS NOT NULL
            """
            params = (trials.TEST_HANDLES[product], product)
    cur.execute(statement + " ORDER BY decided_at DESC,handle,status,is_test LIMIT 50", params)
    return [{
        "handle": row["handle"],
        "status": row["status"],
        "decided_at": row["decided_at"].astimezone(timezone.utc).isoformat(),
        "is_test": bool(row["is_test"]),
    } for row in cur.fetchall()]
