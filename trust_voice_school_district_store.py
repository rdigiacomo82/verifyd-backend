"""Additive district persistence schema. Not registered or executed automatically.

Only a future verified operator workflow may create districts or approve members.
A school setup proposal is not authorization. No student or guardian records here.
"""
from database import get_db

DDL = (
    """CREATE TABLE IF NOT EXISTS verifyd_safety_districts (
        district_id TEXT PRIMARY KEY,
        display_name TEXT NOT NULL,
        office_phone TEXT NOT NULL DEFAULT '',
        office_email TEXT NOT NULL DEFAULT '',
        verified_at TIMESTAMPTZ,
        verified_by TEXT REFERENCES verifyd_identities(id),
        revoked_at TIMESTAMPTZ,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )""",
    """CREATE TABLE IF NOT EXISTS verifyd_safety_district_members (
        district_id TEXT NOT NULL REFERENCES verifyd_safety_districts(district_id),
        identity_id TEXT NOT NULL REFERENCES verifyd_identities(id),
        role TEXT NOT NULL CHECK(role IN ('superintendent','deputy','safety_coordinator','communications')),
        proposed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        verified_at TIMESTAMPTZ,
        verified_by TEXT REFERENCES verifyd_identities(id),
        accepted_at TIMESTAMPTZ,
        revoked_at TIMESTAMPTZ,
        PRIMARY KEY(district_id,identity_id)
    )""",
    """CREATE TABLE IF NOT EXISTS verifyd_safety_district_school_links (
        school_id TEXT PRIMARY KEY REFERENCES verifyd_safety_training_schools(school_id),
        district_id TEXT NOT NULL REFERENCES verifyd_safety_districts(district_id),
        proposed_by TEXT NOT NULL REFERENCES verifyd_identities(id),
        proposed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        school_accepted_at TIMESTAMPTZ,
        district_accepted_at TIMESTAMPTZ,
        verified_at TIMESTAMPTZ,
        verified_by TEXT REFERENCES verifyd_identities(id),
        dashboard_allowed BOOLEAN NOT NULL DEFAULT FALSE,
        revoked_at TIMESTAMPTZ
    )""",
    """CREATE INDEX IF NOT EXISTS verifyd_safety_district_school_lookup
        ON verifyd_safety_district_school_links(district_id)""",
    """CREATE INDEX IF NOT EXISTS verifyd_safety_district_member_lookup
        ON verifyd_safety_district_members(identity_id)""",
)


def ensure_schema():
    # Explicit invocation by a future gated adapter, after base Safety schema.
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("SELECT pg_advisory_xact_lock(hashtext('verifyd_safety_district_schema_v1'))")
        for statement in DDL:
            cur.execute(statement)


def dashboard_schools(cur, district_id: str, identity_id: str):
    """Return linked school IDs only; no roster, incident details or media grants.

    Caller must authenticate identity_id, check feature flags and revalidate
    school consent/readiness before fetching any school status.
    """
    cur.execute("""SELECT l.school_id
        FROM verifyd_safety_district_school_links l
        JOIN verifyd_safety_districts d ON d.district_id=l.district_id
        JOIN verifyd_safety_district_members m ON m.district_id=d.district_id
        JOIN verifyd_identities i ON i.id=m.identity_id
        WHERE d.district_id=%s AND m.identity_id=%s
          AND i.status='active' AND i.email_verified
          AND d.verified_at IS NOT NULL AND d.verified_by IS NOT NULL AND d.revoked_at IS NULL
          AND m.verified_at IS NOT NULL AND m.verified_by IS NOT NULL
          AND m.accepted_at IS NOT NULL AND m.revoked_at IS NULL
          AND l.verified_at IS NOT NULL AND l.verified_by IS NOT NULL
          AND l.school_accepted_at IS NOT NULL AND l.district_accepted_at IS NOT NULL
          AND l.revoked_at IS NULL AND l.dashboard_allowed
        ORDER BY l.school_id""", (district_id, identity_id))
    return [row["school_id"] for row in cur.fetchall()]
