"""Bounded private attachment release after an existing authorization check."""
import asyncio
import hashlib
import hmac
import re
import tempfile
from fastapi import HTTPException
from upload_scan_gate import require_bytes_scan


def verified_payload(client, bucket, row, flow):
    if flow == "CIRCLE_EMAIL":
        size, status, limit = row.get("byte_size"), row.get("scan_status"), 8*1024*1024
    elif flow == "CIRCLE_ATTACHMENT":
        size, status, limit = row.get("size_bytes"), row.get("malware_status"), 32*1024*1024
    else:
        raise ValueError("unsupported delivery flow")
    if status == "blocked":
        raise HTTPException(422, detail={"error":"attachment_security_blocked"})
    digest = row.get("sha256")
    snapshot = tempfile.TemporaryFile()
    try:
        if type(size) is not int or not 0 < size <= limit or not re.fullmatch("[a-f0-9]{64}", digest):
            raise ValueError()
        obj = client.get_object(Bucket=bucket, Key=row["storage_key"])
        body = obj["Body"]
        try:
            if obj.get("ContentLength") != size:
                raise ValueError()
            total = 0
            observed = hashlib.sha256()
            for chunk in body.iter_chunks(chunk_size=65536):
                total += len(chunk)
                if total > size:
                    raise ValueError()
                observed.update(chunk)
                snapshot.write(chunk)
        finally:
            body.close()
        if total != size or not hmac.compare_digest(observed.hexdigest(), digest):
            raise ValueError()
    except Exception:
        snapshot.close()
        raise HTTPException(503, detail={"error":"attachment_integrity_unavailable"}) from None
    # This is called from synchronous FastAPI routes outside DB transactions.
    try:
        snapshot.seek(0)
        if status != "clean" and asyncio.run(require_bytes_scan(flow, snapshot.read())) is not True:
            raise HTTPException(503, detail={"error":"attachment_scan_unavailable"})
        snapshot.seek(0)
        return snapshot
    except BaseException:
        snapshot.close()
        raise


def stream(snapshot):
    with snapshot:
        while chunk := snapshot.read(65536):
            yield chunk


def same_record(before, after, status_column):
    if not after or any(before.get(k) != after.get(k) for k in
                        ("storage_key", "sha256", status_column, "owner_id", "mail_id", "conversation_id")):
        raise HTTPException(409, detail={"error":"attachment_changed"})
