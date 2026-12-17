"""Read-only VeriFYD Circle/Trust Voice administrative reporting.

Attach to the existing /trust-voice identity router. This module does not touch
message bodies, attachments, or device-local accessibility/activity settings.
"""
from __future__ import annotations

import hmac
import os
from datetime import datetime, timezone

from fastapi import APIRouter, Header, HTTPException, Response
from database import get_db

router = APIRouter(tags=["Trust Voice Admin"])

# All figures are aggregates of existing database records. No tables are created.
_REPORT_SQL = """
SELECT
    i.id, i.email_lower AS email, i.handle, i.display_name, i.status, i.created_at,
    COALESCE(s.login_sessions, 0) AS login_sessions,
    s.last_login_at, s.last_session_activity,
    COALESCE(m.messages_sent, 0) AS messages_sent,
    COALESCE(c.calls_placed, 0) AS calls_placed,
    COALESCE(r.calls_received, 0) AS calls_received,
    COALESCE(g.group_videos_started, 0) AS group_videos_started
FROM verifyd_identities AS i
LEFT JOIN (
    SELECT identity_id,
           COUNT(*) AS login_sessions,
           MAX(created_at) AS last_login_at,
           MAX(COALESCE(last_seen_at, created_at)) AS last_session_activity
    FROM verifyd_voice_sessions
    GROUP BY identity_id
) AS s ON s.identity_id = i.id
LEFT JOIN (
    SELECT sender_identity_id, COUNT(*) AS messages_sent
    FROM verifyd_voice_messages
    GROUP BY sender_identity_id
) AS m ON m.sender_identity_id = i.id
LEFT JOIN (
    SELECT caller_identity_id, COUNT(*) AS calls_placed
    FROM verifyd_voice_calls
    GROUP BY caller_identity_id
) AS c ON c.caller_identity_id = i.id
LEFT JOIN (
    SELECT callee_identity_id, COUNT(*) AS calls_received
    FROM verifyd_voice_calls
    GROUP BY callee_identity_id
) AS r ON r.callee_identity_id = i.id
LEFT JOIN (
    SELECT started_by_identity_id, COUNT(*) AS group_videos_started
    FROM verifyd_voice_group_video_sessions
    GROUP BY started_by_identity_id
) AS g ON g.started_by_identity_id = i.id
ORDER BY i.created_at DESC
"""


def _require_admin(supplied: str) -> None:
    """Match existing ADMIN_KEY, but never accept a missing key or a URL query key."""
    configured = (os.environ.get("ADMIN_KEY") or "").strip()
    provided = (supplied or "").strip()
    if not configured or not provided or not hmac.compare_digest(configured, provided):
        raise HTTPException(status_code=401, detail="unauthorized")


@router.get("/admin/overview")
def trust_voice_admin_overview(
    response: Response,
    x_verifyd_admin_key: str = Header(default="", alias="X-VeriFYD-Admin-Key"),
):
    """Administrative identity/usage counts only. Excludes private communication content."""
    _require_admin(x_verifyd_admin_key)
    response.headers["Cache-Control"] = "no-store, private"
    response.headers["Pragma"] = "no-cache"

    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(_REPORT_SQL)
        users = [dict(row) for row in cur.fetchall()]

    summary = {
        "registered_accounts": len(users),
        "active_accounts": sum(1 for u in users if u["status"] == "active"),
        "accounts_with_login_history": sum(1 for u in users if u["login_sessions"] > 0),
        "login_sessions_created": sum(int(u["login_sessions"]) for u in users),
        "messages_sent": sum(int(u["messages_sent"]) for u in users),
        "call_records": sum(int(u["calls_placed"]) for u in users),
        "group_video_sessions_started": sum(int(u["group_videos_started"]) for u in users),
    }
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "summary": summary,
        "users": users,
        "notes": {
            "login_sessions_created": "Cumulative sessions, not simultaneous online users.",
            "call_records": "Calls initiated, including unanswered and failed attempts.",
            "messages_sent": "Message records, not private message content.",
            "group_video_sessions_started": "Sessions initiated, not necessarily completed.",
            "activity_progress": "Device-local activities are not reported here.",
        },
    }


# Product-specific record sources. Each query returns only an account key,
# count and last recorded timestamp. Never select private content or credentials.
_PRODUCT_SOURCES = {
    "docs": (
        ("sessions", "verifyd_docs_sessions", "owner_email", "expires_at - interval '24 hours'", "expires_at > NOW()"),
        ("bulk_jobs", "verifyd_docs_bulk_access", "owner_email", "submitted_at", "TRUE"),
    ),
    "classroom": (
        ("teacher_profiles", "verifyd_circle_teacher_profiles", "identity_id", "updated_at", "TRUE"),
        ("classes", "verifyd_circle_classes", "teacher_id", "created_at", "TRUE"),
        ("enrollments", "verifyd_circle_class_members", "student_id", "requested_at", "status = 'approved'"),
        ("assignments", "verifyd_circle_class_assignments", "author_id", "created_at", "status = 'published'"),
        ("submissions", "verifyd_circle_class_submissions", "student_id", "submitted_at", "submitted_at IS NOT NULL"),
        ("personal_coursework", "verifyd_circle_personal_coursework", "identity_id", "updated_at", "TRUE"),
    ),
    "therapy": (
        ("professional_applications", "verifyd_therapy_professional_applications", "identity_id", "submitted_at", "TRUE"),
        ("practice_sessions", "verifyd_therapy_rank_sessions", "identity_id", "created_at", "TRUE"),
        ("completed_sessions", "verifyd_therapy_rank_sessions", "identity_id", "completed_at", "completed_at IS NOT NULL"),
    ),
    "handle": (
        ("handle_only_registrations", "verifyd_identities", "id", "created_at", "status = 'handle_only'"),
        ("allocations", "verifyd_universal_handle_registry", "identity_id", "created_at", "TRUE"),
        ("certificates", "verifyd_handle_certificates", "identity_id", "issued_at", "TRUE"),
    ),
}

_PRODUCT_NOTES = {
    "docs": "Accounts with retained, valid Docs sessions or attributed bulk jobs. Expired or signed-out sessions are deleted by the app; historical logins and shared certification records are not included.",
    "classroom": "Accounts identified by Classroom teacher, class, approved enrollment, published assignment, submission or personal coursework records. Shared Circle login history and coursework content are excluded.",
    "therapy": "Accounts identified by professional applications or non-clinical practice activity sessions. Clinical client membership, programs, tasks, responses, diagnoses and treatment data are excluded. Device-local activity and shared logins are not counted.",
    "handle": "Accounts with standalone handle-only registration, registry allocations or registration certificates. The namespace registry may include existing Circle identities; these are registration records, not proof of standalone Handle app use.",
}


def _product_report(cur, product):
    sources = _PRODUCT_SOURCES[product]
    available = {}
    events = {}
    for key, table, owner, timestamp, condition in sources:
        cur.execute("SELECT to_regclass(%s) AS present", ('public.' + table,))
        available[key] = bool(cur.fetchone()["present"])
        if not available[key]:
            continue
        # Identifiers and predicates come exclusively from the static allowlist.
        account = f"LOWER(TRIM({owner}))" if product == "docs" else owner
        cur.execute(f"""SELECT {account} AS account, COUNT(*) AS total,
                     MAX({timestamp}) AS last_recorded_at FROM public.{table}
                     WHERE {owner} IS NOT NULL AND {condition} GROUP BY {account}""")
        for row in cur.fetchall():
            if not row["account"]:
                continue
            entry = events.setdefault(row["account"], {"metrics": {}, "last_recorded_at": None})
            entry["metrics"][key] = int(row["total"])
            when = row["last_recorded_at"]
            if when is not None:
                when = when.isoformat() if hasattr(when, "isoformat") else str(when)
                if entry["last_recorded_at"] is None or when > entry["last_recorded_at"]:
                    entry["last_recorded_at"] = when
    users = []
    # Fetch only accounts identified by the selected application's records.
    if events and product != "docs":
        cur.execute("""SELECT id, email_lower AS email, handle, display_name, status, created_at
                    FROM public.verifyd_identities WHERE id = ANY(%s)""", (list(events),))
        identity_rows = {row["id"]: dict(row) for row in cur.fetchall()}
    else:
        identity_rows = {}
    for account, entry in events.items():
        if product == "docs":
            user = {"id": account, "email": account, "handle": None, "display_name": None,
                    "status": "active_session" if entry["metrics"].get("sessions", 0) else "recorded", "created_at": None}
        else:
            user = identity_rows.get(account)
            if user is None:
                continue
        user = dict(user)
        user["last_recorded_at"] = entry["last_recorded_at"]
        user["metrics"] = {key: entry["metrics"].get(key, 0) if available[key] else None for key, *_ in sources}
        users.append(user)
    users.sort(key=lambda row: (row["last_recorded_at"] or "", row["id"]), reverse=True)
    summary = {
        "accounts": len(users) if any(available.values()) else None,
        "active_accounts": sum(u["status"] in ("active", "active_session", "handle_only") for u in users) if (available.get("sessions") if product == "docs" else any(available.values())) else None,
        **{key: sum(u["metrics"][key] for u in users) if available[key] else None for key, *_ in sources},
    }
    return {"product": product, "generated_at": datetime.now(timezone.utc).isoformat(),
            "summary": summary, "users": users, "sources": available, "note": _PRODUCT_NOTES[product]}


@router.get("/admin/products/{product}")
def trust_voice_admin_product(
    product: str, response: Response,
    x_verifyd_admin_key: str = Header(default="", alias="X-VeriFYD-Admin-Key"),
):
    """Read-only, owner-key-protected, product-scoped account reporting."""
    _require_admin(x_verifyd_admin_key)
    response.headers["Cache-Control"] = "no-store, private"
    response.headers["Pragma"] = "no-cache"
    if product not in _PRODUCT_SOURCES:
        raise HTTPException(status_code=404, detail="unknown product")
    with get_db() as conn:
        return _product_report(conn.cursor(), product)
