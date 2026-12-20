"""Operator-only, version-bound legacy R2 audit; no public API or data movement.

Default is metadata inventory. --inspect is explicitly bounded and uses the
existing privately authenticated quarantine scanner. A separate database
ledger contains only hashes, sizes, verdicts and timestamps, not raw keys,
file bytes, owner data, or credentials. Never use the ledger as proof a changed
object is clean. This candidate does not alter application delivery or impose
smaller limits on existing uploads, and never deletes/quarantines originals.
"""
from __future__ import annotations
import asyncio
from collections import Counter
import hashlib
import time

MIB=1024*1024
MAX_BYTES=32*MIB
MAX_BATCH=8
FLOW="LEGACY_R2_AUDIT"
PREFIXES={
    "verifyd-videos": ("uploads/","certified/","certified-photos/","certified-documents/",
                       "certified-audio/","certified-files/","trust-desk/","lens/"),
    "verifyd-docs-private": ("uploads/","certified/","certified-photos/","certified-documents/",
                            "certified-audio/","certified-files/","trust-desk/"),
    "verifyd-trust-voice-private": ("trust-voice/group-video-recordings/",),
}

def key_hash(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()

def eligible(bucket,key):
    return isinstance(key,str) and any(key.startswith(p) for p in PREFIXES.get(bucket,()))

def inspect_object(client,bucket,key,size,etag,scan):
    if not eligible(bucket,key) or not etag or not isinstance(size,int) or not 0<size<=MAX_BYTES:
        return "unsupported",None
    before=client.head_object(Bucket=bucket,Key=key)
    if before.get("ETag")!=etag or before.get("ContentLength")!=size:
        return "changed",None
    obj=client.get_object(Bucket=bucket,Key=key,IfMatch=etag)
    body=obj["Body"]
    try:
        if obj.get("ETag")!=etag or obj.get("ContentLength")!=size:
            return "changed",None
        payload=body.read(size+1)
    finally:
        body.close()
    if len(payload)!=size:
        return "changed",None
    digest=hashlib.sha256(payload).hexdigest()
    from fastapi import HTTPException
    try:
        accepted=asyncio.run(scan(FLOW,payload))
        verdict="no_detection" if accepted is True else "unavailable"
    except HTTPException as exc:
        verdict="blocked_by_policy" if exc.status_code==422 else "unavailable"
    finally:
        del payload
    if verdict=="unavailable":
        return verdict,None
    after=client.head_object(Bucket=bucket,Key=key)
    if after.get("ETag")!=etag or after.get("ContentLength")!=size:
        return "changed",None
    return verdict,digest

class Ledger:
    def __init__(self,connect):
        self.connect=connect
    def initialize(self):
        with self.connect() as c:
            c.cursor().execute("""CREATE TABLE IF NOT EXISTS verifyd_legacy_r2_scan_audit_v1 (
                   bucket TEXT NOT NULL, object_key_sha256 TEXT NOT NULL,
                   object_version_sha256 TEXT NOT NULL, size_bytes BIGINT NOT NULL,
                   content_sha256 TEXT NOT NULL, scan_verdict TEXT NOT NULL
                     CHECK (scan_verdict IN ('no_detection','blocked_by_policy')),
                   scanned_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                   PRIMARY KEY(bucket,object_key_sha256,object_version_sha256,size_bytes))""")
    def seen(self,bucket,key,etag,size):
        with self.connect() as c:
            q=c.cursor()
            q.execute("""SELECT scan_verdict FROM verifyd_legacy_r2_scan_audit_v1
                WHERE bucket=%s AND object_key_sha256=%s AND object_version_sha256=%s AND size_bytes=%s
                AND (scan_verdict='blocked_by_policy' OR scanned_at>now()-interval '30 days')""",
                (bucket,key_hash(key),key_hash(etag),size))
            return q.fetchone() is not None
    def save(self,bucket,key,etag,size,digest,verdict):
        if verdict not in {"no_detection","blocked_by_policy"} or not digest:
            raise ValueError("definitive verdict required")
        with self.connect() as c:
            c.cursor().execute("""INSERT INTO verifyd_legacy_r2_scan_audit_v1
                (bucket,object_key_sha256,object_version_sha256,size_bytes,content_sha256,scan_verdict)
                VALUES (%s,%s,%s,%s,%s,%s)
                ON CONFLICT(bucket,object_key_sha256,object_version_sha256,size_bytes)
                DO UPDATE SET content_sha256=EXCLUDED.content_sha256,
                    scan_verdict=EXCLUDED.scan_verdict,scanned_at=now()
                WHERE verifyd_legacy_r2_scan_audit_v1.scan_verdict<>'blocked_by_policy'""",
                (bucket,key_hash(key),key_hash(etag),size,digest,verdict))

def batch(client,bucket,*,scan=None,ledger=None,limit=MAX_BATCH,pause=time.sleep,prefix=None):
    if bucket not in PREFIXES or not 1<=limit<=MAX_BATCH:
        raise ValueError("fixed bucket and bounded batch required")
    if prefix is not None and prefix not in PREFIXES[bucket]:
        raise ValueError("fixed source prefix required")
    if (scan is None)!=(ledger is None):
        raise ValueError("scan and ledger must be enabled together")
    count=Counter()
    visited=0
    options={"Bucket":bucket,"PaginationConfig":{"PageSize":1000,"MaxItems":20000}}
    if prefix is not None:options["Prefix"]=prefix
    for page in client.get_paginator("list_objects_v2").paginate(**options):
        for entry in page.get("Contents",[]):
            count["listed"]+=1
            key,size,etag=entry.get("Key"),entry.get("Size"),entry.get("ETag")
            if not eligible(bucket,key) or (prefix is not None and not key.startswith(prefix)):
                count["other_prefix"]+=1; continue
            if not isinstance(size,int) or not 0<size<=MAX_BYTES or not etag:
                count["unsupported_size_or_version"]+=1; continue
            if scan is None:
                count["within_current_scan_limit"]+=1; continue
            if ledger.seen(bucket,key,etag,size):
                count["already_recorded"]+=1; continue
            visited+=1
            try: verdict,digest=inspect_object(client,bucket,key,size,etag,scan)
            except Exception: verdict,digest="unavailable",None
            count[verdict]+=1
            if verdict in {"no_detection","blocked_by_policy"}:
                ledger.save(bucket,key,etag,size,digest,verdict)
            print("LEGACY_R2_AUDIT_PROGRESS",dict(count),flush=True)
            if verdict=="unavailable" or visited>=limit:
                return dict(count)
            pause(15)
    return dict(count)

if __name__=="__main__":
    import argparse
    import os
    from contextlib import contextmanager
    import psycopg2
    import storage
    from trust_voice_attachments import _get_attachment_client,TRUST_VOICE_BUCKET
    from upload_scan_gate import enabled,require_bytes_scan
    p=argparse.ArgumentParser()
    p.add_argument("--bucket",required=True,choices=list(PREFIXES))
    p.add_argument("--prefix",help="Optional exact reviewed source prefix")
    p.add_argument("--inspect",action="store_true")
    p.add_argument("--limit",type=int,default=MAX_BATCH)
    args=p.parse_args()
    if os.getenv("RENDER_SERVICE_ID")!="srv-d6346v1r0fns73ec6ll0":
        raise SystemExit("existing production backend operator context required")
    if args.bucket=="verifyd-videos":
        client,bucket=storage._get_client(),storage.BUCKET
    elif args.bucket=="verifyd-docs-private":
        client,bucket=storage.docs_storage_target("docs-audit")
    else:
        client,bucket=_get_attachment_client(),TRUST_VOICE_BUCKET
    if bucket!=args.bucket:
        raise SystemExit("configured source bucket does not match")
    if not args.inspect:
        print("LEGACY_R2_INVENTORY",batch(client,bucket,limit=args.limit,prefix=args.prefix))
    else:
        if os.getenv("VERIFYD_UPLOAD_SCANNER_TRANSPORT")!="r2_production" or not enabled(FLOW):
            raise SystemExit("private legacy audit gate is not enabled")
        @contextmanager
        def connect():
            db=psycopg2.connect(os.environ["DATABASE_URL"],connect_timeout=5,
                                 options="-c statement_timeout=5000 -c lock_timeout=1000")
            try:
                with db: yield db
            finally: db.close()
        ledger=Ledger(connect); ledger.initialize()
        print("LEGACY_R2_AUDIT_RESULT",batch(client,bucket,scan=require_bytes_scan,ledger=ledger,limit=args.limit,prefix=args.prefix))
