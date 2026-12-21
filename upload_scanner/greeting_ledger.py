"""Read-only optional greeting preverification, not an authorization mechanism."""
import hashlib
from fastapi import HTTPException
from upload_scanner.legacy_r2_audit import (GREETING_BUCKET, GREETING_PREFIX,
                                          GREETING_VERDICT_MAX_AGE_HOURS, key_hash)

def exact_greeting_verdict(bucket, key, etag, payload, *, connect=None):
    """Only a recent signed-scan ledger record for exact bytes can skip scanning.
    Missing/old/different digest falls back to the existing whole-file gate.
    A policy hold wins even when the digest differs. Database failure is closed.
    """
    if (bucket != GREETING_BUCKET or not isinstance(key, str)
            or not key.startswith(GREETING_PREFIX)
            or not isinstance(etag, str) or not etag
            or type(payload) is not bytes or not 0 < len(payload) <= 3 * 1024 * 1024):
        return False
    try:
        if connect is None:
            from database import get_db
            connect = get_db
        with connect() as db:
            with db.cursor() as cur:
                cur.execute("""SELECT scan_verdict, content_sha256,
                    scanned_at > now() - make_interval(hours => %s) AS fresh
                    FROM verifyd_legacy_r2_scan_audit_v1
                    WHERE bucket=%s AND object_key_sha256=%s
                    AND object_version_sha256=%s AND size_bytes=%s""",
                    (GREETING_VERDICT_MAX_AGE_HOURS, bucket, key_hash(key), key_hash(etag), len(payload)))
                row = cur.fetchone()
    except Exception:
        raise HTTPException(503, detail={"error": "greeting_security_unavailable"}) from None
    if row is None:
        return False
    if row["scan_verdict"] == "blocked_by_policy":
        raise HTTPException(422, detail={"error": "upload_scan_blocked"})
    return (row["scan_verdict"] == "no_detection" and row["fresh"] is True
            and row["content_sha256"] == hashlib.sha256(payload).hexdigest())
