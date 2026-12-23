"""Opt-in denial of previously blocked exact R2 versions on direct delivery.

This is NOT a clean-verdict requirement: an unknown version remains unverified.
Do not use it for presigned URLs, Redis, or other unreviewed paths. The caller
must perform the existing authorization first and must propagate HTTPException
without trying an alternative storage path on policy or lookup failure.
"""
from __future__ import annotations
import os
import re
from fastapi import HTTPException
from upload_scanner.legacy_r2_audit import eligible, key_hash

FLAG = "VERIFYD_LEGACY_DIRECT_DELIVERY_GUARD"

def _unavailable():
    return HTTPException(503, detail="File security status temporarily unavailable.")

def _blocked():
    return HTTPException(422, detail="File unavailable under security policy.")

def _is_blocked(bucket, key, etag, size, connect=None):
    if connect is None:
        from database import get_db
        connect = get_db
    with connect() as db:
        with db.cursor() as cursor:
            cursor.execute(
                """SELECT 1 FROM verifyd_legacy_r2_scan_audit_v1
                WHERE bucket=%s AND object_key_sha256=%s
                AND object_version_sha256=%s AND size_bytes=%s
                AND scan_verdict='blocked_by_policy'""",
                (bucket, key_hash(key), key_hash(etag), size),
            )
            return cursor.fetchone() is not None

def _full_length(obj, requested_range):
    length = obj.get("ContentLength")
    if type(length) is not int or length < 0:
        raise _unavailable()
    content_range = obj.get("ContentRange")
    if requested_range is None and content_range is None:
        return length
    if not isinstance(content_range, str) or len(content_range) > 90:
        raise _unavailable()
    match = re.fullmatch(r"bytes ([0-9]{1,20})-([0-9]{1,20})/([0-9]{1,20})", content_range)
    if match is None:
        raise _unavailable()
    first, last, total = map(int, match.groups())
    if not 0 <= first <= last < total or last-first+1 != length:
        raise _unavailable()
    return total

def guarded_get_object(client, bucket, key, *, connect=None, requested_range=None):
    """Inspect the actual GET metadata, not a potentially stale HEAD result."""
    args = {"Bucket": bucket, "Key": key}
    if requested_range is not None:
        args["Range"] = requested_range
    if not eligible(bucket, key):
        return client.get_object(**args)
    flag = os.getenv(FLAG, "0")
    if flag not in ("0", "1"):
        raise _unavailable()
    obj = client.get_object(**args)
    if flag == "0":
        return obj
    try:
        etag = obj.get("ETag")
        if not isinstance(etag, str) or not etag:
            raise _unavailable()
        # A partial response must be checked against the complete object size
        # from R2 metadata; otherwise a flagged recording could be streamed
        # using a byte range that does not match the full ledger size.
        size = _full_length(obj, requested_range)
        try:
            blocked = _is_blocked(bucket, key, etag, size, connect)
        except Exception:
            raise _unavailable() from None
        if blocked:
            raise _blocked()
        return obj
    except BaseException:
        try:
            obj["Body"].close()
        except Exception:
            pass
        raise

def stream_body(body):
    try:
        yield from body.iter_chunks(chunk_size=1024*1024)
    finally:
        body.close()


def check_certified_delivery(bucket, cid, *, package=False, connect=None, media=None):
    """Refuse mutable links and fallback copies for a policy-blocked key.

    Redirects cannot bind a client to a particular ETag. Hold the same
    certificate across plan folders until review even after replacement.
    """
    flag = os.getenv(FLAG, "0")
    if flag == "0":
        return
    if flag != "1" or not isinstance(cid, str) or not cid or any(
        part in cid for part in ("/", "\\", "%", "?", "#", "\r", "\n", "\t")
    ):
        raise _unavailable()
    prefix, suffix = ("certified-files", ".zip") if package else ("certified-documents", ".pdf")
    formats = {
        "video": ("certified", (".mp4",)),
        "audio": ("certified-audio", (".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".oga", ".opus", ".webm")),
        "photo": ("certified-photos", (".jpg", ".png", ".webp")),
        "desk": ("trust-desk", (".zip",)),
    }
    if media is None:
        extensions = (suffix,)
    elif media in formats and not package:
        prefix, extensions = formats[media]
    else:
        raise _unavailable()
    keys = [f"{prefix}/{plan}/{cid}{extension}"
            for plan in ("pro", "creator", "enterprise", "free") for extension in extensions]
    if not all(eligible(bucket, key) for key in keys):
        raise _unavailable()
    try:
        if connect is None:
            from database import get_db
            connect = get_db
        with connect() as db:
            with db.cursor() as cursor:
                cursor.execute(
                    """SELECT 1 FROM verifyd_legacy_r2_scan_audit_v1
                    WHERE bucket=%s AND object_key_sha256=ANY(%s)
                    AND scan_verdict='blocked_by_policy' LIMIT 1""",
                    (bucket, [key_hash(key) for key in keys]),
                )
                blocked = cursor.fetchone() is not None
    except Exception:
        raise _unavailable() from None
    if blocked:
        raise _blocked()

LENS_FLAG = "VERIFYD_LEGACY_LENS_DELIVERY_GUARD"


def check_lens_installer_delivery(bucket, key, *, connect=None):
    """Hold a mutable installer URL if its audited key has a policy block.

    Off until independently reviewed and verified. No claim that an unknown
    installer is clean; this does not revoke URLs already issued.
    """
    flag = os.getenv(LENS_FLAG, "0")
    if flag == "0":
        return
    if (flag != "1" or key != "lens/releases/current/VeriFYD_Lens_Setup.exe"
            or not eligible(bucket, key)):
        raise _unavailable()
    try:
        if connect is None:
            from database import get_db
            connect = get_db
        with connect() as db:
            with db.cursor() as cursor:
                cursor.execute(
                    """SELECT 1 FROM verifyd_legacy_r2_scan_audit_v1
                    WHERE bucket=%s AND object_key_sha256=%s
                    AND scan_verdict='blocked_by_policy' LIMIT 1""",
                    (bucket, key_hash(key)),
                )
                blocked = cursor.fetchone() is not None
    except Exception:
        raise _unavailable() from None
    if blocked:
        raise _blocked()
