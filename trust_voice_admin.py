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


def dashboard_review_email():
    """Server-controlled mailbox for owner codes. Never accept an address from a client."""
    address = (os.getenv("VERIFYD_DASHBOARD_REVIEW_EMAIL") or "").strip().lower()
    return address or "support@vfvid.com"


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


# These are organization-wide queue sizes. The admin key cannot identify a
# particular reviewer or grant permission to read cases or take decisions.
# Keep the predicates in sync with the individual products' review queues.
def _review_sources():
    def enabled(name):
        return os.getenv(name, "").strip().lower() in {"1", "true", "on", "yes"}

    yield "handle", "organizations", """
        FROM public.vf_org_requests WHERE state = 'pending'"""
    yield "safety", "schools", """
        FROM public.verifyd_safety_school_applications a
        JOIN public.verifyd_identities i ON i.id = a.applicant_id
        WHERE a.status = 'pending'"""
    yield "safety", "administrators", """
        FROM public.verifyd_safety_school_admin_nominations n
        JOIN public.verifyd_safety_training_schools s ON s.school_id = n.school_id
        JOIN public.verifyd_identities i ON i.id = n.candidate_id
        JOIN public.verifyd_identities nom ON nom.id = n.nominated_by
        WHERE n.status = 'pending'"""
    if enabled("VERIFYD_SAFETY_LIVE_COMMS_ENABLED") and enabled("VERIFYD_SAFETY_DISTRICT_CONNECT_ENABLED"):
        yield "safety", "districts", """
            FROM public.verifyd_safety_district_applications a
            JOIN public.verifyd_identities i ON i.id = a.applicant_id
            WHERE a.status = 'pending'"""
        if enabled("VERIFYD_SAFETY_DISTRICT_INVITATIONS_ENABLED"):
            yield "safety", "district_members", """
                FROM public.verifyd_safety_district_member_requests q
                JOIN public.verifyd_safety_district_invitations v USING(invitation_id)
                JOIN public.verifyd_identities i ON i.id = q.identity_id
                JOIN public.verifyd_safety_districts d ON d.district_id = q.district_id
                JOIN public.verifyd_safety_district_school_links l
                  ON l.school_id = v.school_id AND l.district_id = q.district_id
                WHERE q.status = 'pending' AND v.revoked_at IS NULL AND v.expires_at > NOW()
                  AND i.status = 'active' AND i.email_verified AND v.email = i.email_lower
                  AND (v.handle_lower = '' OR v.handle_lower = i.handle_lower)
                  AND l.verified_at IS NOT NULL AND l.revoked_at IS NULL AND d.revoked_at IS NULL"""
            yield "safety", "school_links", """
                FROM public.verifyd_safety_district_school_links l
                JOIN public.verifyd_safety_training_schools s ON s.school_id = l.school_id
                JOIN public.verifyd_safety_districts d ON d.district_id = l.district_id
                WHERE l.school_id = ANY(%(schools)s) AND l.revoked_at IS NULL AND l.verified_at IS NULL
                  AND l.school_accepted_at IS NOT NULL AND l.district_accepted_at IS NOT NULL
                  AND d.verified_at IS NOT NULL AND d.verified_by IS NOT NULL AND d.revoked_at IS NULL
                  AND EXISTS (
                    SELECT 1 FROM public.verifyd_safety_district_invitations v
                    JOIN public.verifyd_safety_training_members p ON p.school_id = v.school_id
                      AND p.identity_id = v.approved_by AND p.role = 'principal'
                    JOIN public.verifyd_identities pi ON pi.id = p.identity_id AND pi.status = 'active' AND pi.email_verified
                    JOIN public.verifyd_safety_district_members m ON m.district_id = v.district_id
                      AND m.identity_id = v.recipient_id AND m.role = v.role
                    JOIN public.verifyd_identities i ON i.id = m.identity_id AND i.status = 'active' AND i.email_verified
                    WHERE v.school_id = l.school_id AND v.district_id = l.district_id
                      AND v.accepted_at IS NOT NULL AND v.approved_at IS NOT NULL AND v.revoked_at IS NULL
                      AND v.email = i.email_lower AND (v.handle_lower = '' OR v.handle_lower = i.handle_lower)
                      AND m.verified_at IS NOT NULL AND m.verified_by IS NOT NULL
                      AND m.accepted_at IS NOT NULL AND m.revoked_at IS NULL)"""
    if enabled("VERIFYD_CIRCLE_THERAPY_REGISTRATION_ENABLED"):
        yield "therapy", "professionals", """
            FROM public.verifyd_therapy_professional_applications a
            JOIN public.verifyd_identities i ON i.id = a.identity_id
            WHERE a.status = 'pending'"""
    if enabled("VERIFYD_CIRCLE_CLASSROOM_ENABLED"):
        yield "classroom", "teachers", """
            FROM public.verifyd_classroom_checks v
            JOIN public.verifyd_identities i ON i.id = v.identity_id
            JOIN public.verifyd_circle_teacher_profiles p ON p.identity_id = v.identity_id
            WHERE v.state = 'pending' AND v.expires_at > NOW()
              AND p.status = 'active' AND i.status = 'active' AND i.email_verified"""
    # Count each post once. Reports after a decision reopen the case.
    yield "circle", "community", """
        FROM public.verifyd_voice_community_posts p
        LEFT JOIN public.verifyd_voice_community_moderation_cases mc ON mc.post_id = p.post_id
        WHERE p.deleted_at IS NULL AND (mc.status = 'pending_public' OR EXISTS (
            SELECT 1 FROM public.verifyd_voice_community_reports r WHERE r.post_id = p.post_id
              AND (mc.updated_at IS NULL OR r.created_at > mc.updated_at)))"""
    if enabled("VERIFYD_CIRCLE_RANKING_ENABLED"):
        yield "circle", "rank_cards", """
            FROM public.verifyd_circle_rank_card_requests WHERE status IN ('requested','review')"""
        if (os.getenv("VERIFYD_WALLET_REQUESTS", "0").lower() in {"1", "true", "on"}
                and os.getenv("VERIFYD_WALLET_DISABLED") != "1"):
            yield "shop", "access", """
                FROM public.vf_wallet_members m JOIN public.verifyd_identities i ON i.id = m.owner_id
                WHERE m.state = 'pending' AND i.status = 'active' AND i.email_verified"""
            yield "shop", "reservations", """
                FROM public.vf_wallet_holds h JOIN public.verifyd_identities i ON i.id = h.owner_id
                WHERE h.state = 'requested' AND i.status = 'active' AND i.email_verified"""


def _review_counts(cur):
    import re
    from psycopg2 import DatabaseError

    sources = list(_review_sources())
    schools = [s.strip() for s in os.getenv("VERIFYD_SAFETY_LIVE_COMMS_SCHOOL_IDS", "").split(",") if s.strip()]
    # Some features initialize storage only on first use. Check table presence
    # once and batch the counts in one statement for the normal refresh path.
    tables = [set(re.findall(r"public\.([a-z0-9_]+)", sql)) for _, _, sql in sources]
    cur.execute("SELECT tablename FROM pg_catalog.pg_tables WHERE schemaname = 'public' AND tablename = ANY(%s)",
                (sorted(set().union(*tables)),))
    present = {r["tablename"] for r in cur.fetchall()}
    queries = {n: sql for n, (_, _, sql) in enumerate(sources) if tables[n] <= present}

    def read(batch):
        if not batch:
            return {}
        # SQL fragments and integer aliases are exclusively server-defined.
        columns = [f"(SELECT COUNT(*) {sql}) AS q{n}" for n, sql in batch.items()]
        cur.execute("SAVEPOINT review_counts")
        try:
            cur.execute("SELECT " + ", ".join(columns), {"schools": schools})
            return dict(cur.fetchone())
        except DatabaseError:
            cur.execute("ROLLBACK TO SAVEPOINT review_counts")
            if len(batch) == 1:
                return {}
        finally:
            cur.execute("RELEASE SAVEPOINT review_counts")
        # Isolate schema drift to the affected queue. A missing count is never zero.
        result = {}
        for n, sql in batch.items():
            result.update(read({n: sql}))
        return result

    results = read(queries)
    queues = {}
    for n, (app, name, _) in enumerate(sources):
        queues.setdefault(app, {})[name] = results.get(f"q{n}")
    from admin_review_trials import enabled as trials_enabled
    if trials_enabled():
        cur.execute("SELECT to_regclass('public.verifyd_dashboard_trials') AS installed")
        if cur.fetchone()["installed"]:
            cur.execute("SELECT product FROM verifyd_dashboard_trials WHERE status='pending'")
            for row in cur.fetchall():
                product = row["product"]
                key = {"therapy":"professionals","handle":"organizations"}.get(product)
                if key and queues.get(product,{}).get(key) is not None:
                    queues[product][key] += 1
    counts, incomplete = {}, []
    for app, items in queues.items():
        known = [value for value in items.values() if value is not None]
        if len(known) != len(items):
            incomplete.append(app)
        counts[app] = sum(known) if known else None
    return {"counts": counts, "queues": queues, "incomplete": incomplete,
            "total": sum(value for value in counts.values() if value is not None),
            "generated_at": datetime.now(timezone.utc).isoformat()}


@router.get("/admin/pending-reviews")
def pending_reviews(
    response: Response,
    x_verifyd_admin_key: str = Header(default="", alias="X-VeriFYD-Admin-Key"),
):
    """Owner-only aggregate counts. Partial totals are lower bounds."""
    _require_admin(x_verifyd_admin_key)
    response.headers["Cache-Control"] = "no-store, private"
    response.headers["Pragma"] = "no-cache"
    with get_db() as conn:
        return _review_counts(conn.cursor())
