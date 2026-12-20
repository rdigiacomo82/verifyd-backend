"""Bounded, operator-only scan of existing Circle mail object versions.

No file is copied to a public destination, overwritten or deleted. No filenames,
IDs, keys or payloads are logged. Only exact verified bytes may acquire the
existing "clean" (no detection) metadata state. Other results remain unchanged.
This is deliberately not a general migration or a download gate.
"""
import asyncio
from collections import Counter
import hashlib
import hmac
import re
import time

MAX_BYTES = 8 * 1024 * 1024
BUCKET = "verifyd-trust-voice-private"
MAX_BATCH = 7

def inspect(row, client, scan, bucket=BUCKET):
    fid, key, size, digest = row
    if (bucket != BUCKET or not isinstance(fid,str) or
            not re.fullmatch(r"tvcfile_[0-9a-f]{32}",fid) or
            not isinstance(key,str) or not key.startswith("circle-email/") or
            not key.rsplit("/",1)[-1].startswith(fid+".") or
            not isinstance(size,int) or not 0 < size <= MAX_BYTES or
            not isinstance(digest,str) or not re.fullmatch(r"[0-9a-f]{64}",digest)):
        return "invalid_metadata"
    before=client.head_object(Bucket=bucket,Key=key)
    etag=before.get("ETag")
    if not etag or before.get("ContentLength") != size:
        return "size_or_version_mismatch"
    result=client.get_object(Bucket=bucket,Key=key,IfMatch=etag)
    body=result["Body"]
    try:
        if result.get("ETag") != etag or result.get("ContentLength") != size:
            return "size_or_version_mismatch"
        payload=body.read(size+1)
    finally:
        body.close()
    if len(payload)!=size or not hmac.compare_digest(hashlib.sha256(payload).hexdigest(),digest):
        return "digest_mismatch"
    from fastapi import HTTPException
    try:
        accepted=asyncio.run(scan("CIRCLE_EMAIL",payload))
    except HTTPException as exc:
        return "blocked" if exc.status_code==422 else "scanner_unavailable"
    finally:
        del payload
    if accepted is not True:
        return "scanner_unavailable"
    after=client.head_object(Bucket=bucket,Key=key)
    if after.get("ETag")!=etag or after.get("ContentLength")!=size:
        return "changed_during_scan"
    return "no_detection"

def run(*, connect, client, scan, bucket, record=False, limit=MAX_BATCH, pause=time.sleep):
    if bucket!=BUCKET or not 1<=limit<=MAX_BATCH:
        raise ValueError("fixed bucket and bounded scan required")
    with connect() as db:
        db.set_session(readonly=True)
        c=db.cursor()
        c.execute("""SELECT file_id,storage_key,byte_size,sha256
            FROM verifyd_circle_email_files WHERE scan_status='not_scanned'
            ORDER BY created_at,file_id LIMIT %s""",(limit,))
        rows=c.fetchall()
    counts=Counter()
    for row in rows:
        try:
            verdict=inspect(row,client,scan,bucket)
        except Exception:
            verdict="storage_unavailable"
        counts[verdict]+=1
        if verdict=="no_detection" and record:
            # Every filename/key is application-generated and uniquely addressed.
            # Match the trusted row identity, digest and length again, after the
            # version check; no records other than this file are modified.
            with connect() as db:
                c=db.cursor()
                c.execute("""UPDATE verifyd_circle_email_files SET scan_status='clean'
                    WHERE file_id=%s AND storage_key=%s AND byte_size=%s AND sha256=%s
                    AND scan_status='not_scanned'""",row)
                counts["metadata_updated"]+=c.rowcount
        print("LEGACY_EMAIL_PROGRESS",dict(counts),flush=True)
        # Do not continue a maintenance batch after any unavailable scanner;
        # leave production's primary upload workload priority.
        if verdict=="scanner_unavailable":
            break
        pause(5)
    return dict(counts)

if __name__=="__main__":
    import argparse
    import os
    import psycopg2
    from contextlib import contextmanager
    from upload_scan_gate import enabled, require_bytes_scan
    from trust_voice_attachments import _get_attachment_client, TRUST_VOICE_BUCKET
    parser=argparse.ArgumentParser()
    parser.add_argument("--record-no-detection",action="store_true")
    parser.add_argument("--limit",type=int,default=MAX_BATCH)
    args=parser.parse_args()
    if (os.getenv("RENDER_SERVICE_ID")!="srv-d6346v1r0fns73ec6ll0" or
            os.getenv("VERIFYD_UPLOAD_SCANNER_TRANSPORT")!="r2_production" or
            not enabled("CIRCLE_EMAIL")):
        raise SystemExit("Production private scanner gate required")
    @contextmanager
    def connection():
        db=psycopg2.connect(os.environ["DATABASE_URL"],connect_timeout=5,
                            options="-c statement_timeout=5000")
        try:
            with db:
                yield db
        finally:
            db.close()
    print("LEGACY_EMAIL_RESULT",run(connect=connection,client=_get_attachment_client(),
          scan=require_bytes_scan,bucket=TRUST_VOICE_BUCKET,
          record=args.record_no_detection,limit=args.limit),flush=True)
