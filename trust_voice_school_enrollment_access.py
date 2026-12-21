"""Per-school enrollment scope. Callers still enforce service switches and user permissions."""
import re


def _activated(cur, school_id):
    # Device/guardian calls can precede registration setup on a fresh database.
    # Do not run application schema changes from a permission check.
    cur.execute("""SELECT 1 FROM pg_catalog.pg_attribute
                   WHERE attrelid=to_regclass('verifyd_safety_school_applications')
                   AND attname='enrollment_activated_at' AND NOT attisdropped""")
    if not cur.fetchone():
        return False
    cur.execute("""SELECT 1 FROM verifyd_safety_school_applications
                   WHERE school_id=%s AND enrollment_activated_at IS NOT NULL
                     AND status='approved' AND reviewed_at IS NOT NULL
                     AND reviewed_by<>applicant_id LIMIT 1""", (school_id,))
    return bool(cur.fetchone())


def in_enrollment_scope(school_id, configured, cur=None):
    """Preserve explicitly configured schools. Never infer a grant from membership."""
    if school_id in configured:
        return True
    if not isinstance(school_id, str) or not re.fullmatch(r"sschool_[0-9a-f]{32}", school_id):
        return False
    if cur is not None:
        return _activated(cur, school_id)
    from database import get_db
    with get_db() as conn, conn.cursor() as cursor:
        return _activated(cursor, school_id)
