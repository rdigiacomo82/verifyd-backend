"""Bounded, owner/version-bound maintenance audit for actual stored voice attachments.
No changes to user objects, user IDs or owner permissions. Only verified no-detection
results update the existing malware_status field. Unavailable/blocked results stay
unscanned and require operator review; no malware verdict is inferred from errors.
"""
import asyncio
from collections import Counter
import hashlib
import hmac
import re
import time

BUCKET="verifyd-trust-voice-private"
MAX_BYTES=32*1024*1024
MAX_BATCH=24

def inspect(row,client,scan,bucket=BUCKET):
    aid,key,size,digest=row
    if (bucket!=BUCKET or not isinstance(aid,str) or
            not re.fullmatch(r"tvatt_[0-9a-f]{32}",aid) or
            not isinstance(key,str) or not key.startswith("trust-voice/attachments/") or
            not key.rsplit("/",1)[-1].startswith(aid+".") or
            not isinstance(size,int) or not 0<size<=MAX_BYTES or
            not isinstance(digest,str) or not re.fullmatch(r"[0-9a-f]{64}",digest)):
        return "invalid_metadata"
    head=client.head_object(Bucket=bucket,Key=key)
    etag=head.get("ETag")
    if not etag or head.get("ContentLength")!=size:
        return "size_or_version_mismatch"
    obj=client.get_object(Bucket=bucket,Key=key,IfMatch=etag)
    body=obj["Body"]
    try:
        if obj.get("ETag")!=etag or obj.get("ContentLength")!=size:
            return "size_or_version_mismatch"
        payload=body.read(size+1)
    finally:
        body.close()
    if len(payload)!=size or not hmac.compare_digest(hashlib.sha256(payload).hexdigest(),digest):
        return "digest_mismatch"
    from fastapi import HTTPException
    try: verified=asyncio.run(scan("CIRCLE_ATTACHMENT",payload))
    except HTTPException as exc:
        return "blocked" if exc.status_code==422 else "scanner_unavailable"
    finally: del payload
    if verified is not True:
        return "scanner_unavailable"
    head=client.head_object(Bucket=bucket,Key=key)
    return "no_detection" if head.get("ETag")==etag and head.get("ContentLength")==size else "changed_during_scan"

def run(*,connect,client,scan,bucket,record=False,limit=MAX_BATCH,pause=time.sleep):
    if bucket!=BUCKET or not 1<=limit<=MAX_BATCH:
        raise ValueError("fixed bucket and bounded scan required")
    with connect() as db:
        db.set_session(readonly=True)
        c=db.cursor()
        c.execute("""SELECT attachment_id,storage_key,size_bytes,sha256
            FROM verifyd_voice_attachments WHERE malware_status='not_scanned'
            ORDER BY created_at,attachment_id LIMIT %s""",(limit,))
        rows=c.fetchall()
    counts=Counter()
    for row in rows:
        try: verdict=inspect(row,client,scan,bucket)
        except Exception: verdict="storage_unavailable"
        counts[verdict]+=1
        if verdict=="no_detection" and record:
            with connect() as db:
                c=db.cursor()
                c.execute("""UPDATE verifyd_voice_attachments SET malware_status='clean'
                    WHERE attachment_id=%s AND storage_key=%s AND size_bytes=%s AND sha256=%s
                    AND malware_status='not_scanned'""",row)
                counts["metadata_updated"]+=c.rowcount
        print("LEGACY_VOICE_PROGRESS",dict(counts),flush=True)
        if verdict=="scanner_unavailable": break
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
            not enabled("CIRCLE_ATTACHMENT")):
        raise SystemExit("Production private scanner gate required")
    @contextmanager
    def connection():
        db=psycopg2.connect(os.environ["DATABASE_URL"],connect_timeout=5,
                            options="-c statement_timeout=5000")
        try:
            with db: yield db
        finally: db.close()
    print("LEGACY_VOICE_RESULT",run(connect=connection,client=_get_attachment_client(),
          scan=require_bytes_scan,bucket=TRUST_VOICE_BUCKET,
          record=args.record_no_detection,limit=args.limit),flush=True)
