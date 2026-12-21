"""One-at-a-time maintenance sweep. Uses the existing private scanner and ledger.

No original data is moved, removed, served, or sent outside the established
quarantine boundary. Progress survives deploys via version-bound ledger rows.
Only the production API service may run this explicitly enabled maintenance job.
"""
from __future__ import annotations
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import tempfile
import time

from upload_scanner import legacy_r2_audit as audit

LOCK = 74176203910421
PAUSE = 20
MAX_RUNTIME = 12 * 3600
MAX_PASSES = 3
GREETING_REFRESH_INTERVAL = 6 * 3600

def entries(client, bucket, *, prefix=None):
    options = {"Bucket": bucket, "PaginationConfig": {"PageSize": 1000}}
    if prefix is not None:
        options["Prefix"] = prefix
    # Do not silently stop at an arbitrary inventory count. The existing
    # deadline bounds runtime, and the version ledger bounds repeat scans.
    for page in client.get_paginator("list_objects_v2").paginate(**options):
        for item in page.get("Contents", []):
            key, size, etag = item.get("Key"), item.get("Size"), item.get("ETag")
            if not audit.eligible(bucket, key) or (prefix is not None and not key.startswith(prefix)):
                continue
            yield key, size, etag

def free_capacity(size):
    if shutil.disk_usage(tempfile.gettempdir()).free < max(256*1024**2, 3*size+256*1024**2):
        return False
    # cgroup v2, when provided by the runtime; avoid memory pressure.
    try:
        current = int(Path("/sys/fs/cgroup/memory.current").read_text())
        maximum = int(Path("/sys/fs/cgroup/memory.max").read_text())
        return current < maximum * 0.65
    except (OSError, ValueError):
        return True

def mailbox_idle(mailbox):
    """Defer to all existing fresh application requests, not just our own jobs."""
    from botocore.exceptions import ClientError
    from upload_scanner.quarantine_mailbox import PREFIX, TTL, object_key
    store = mailbox.store
    page = store.client.list_objects_v2(Bucket=store.bucket,Prefix=PREFIX+"request/",MaxKeys=1000)
    if page.get("IsTruncated"):
        return False
    now = datetime.now(timezone.utc)
    for row in page.get("Contents", []):
        age = (now-row["LastModified"]).total_seconds()
        if age >= TTL:
            continue
        key = row["Key"]
        jid = key.removeprefix(PREFIX+"request/")
        try:
            result = object_key(jid,"result")
        except Exception:
            return False
        try:
            store.client.head_object(Bucket=store.bucket,Key=result)
        except ClientError as exc:
            if exc.response.get("Error",{}).get("Code") in ("404","NotFound","NoSuchKey"):
                return False
            raise
    return True

def sweep(sources, ledger, mailbox, scan, *, ready=None, clock=time.monotonic,
          sleep=time.sleep, deadline=None, emit=None, greetings_only=False):
    """Independent passes; a transient failure never becomes a clean verdict."""
    deadline = clock()+MAX_RUNTIME if deadline is None else deadline
    ready = ready or (lambda size: free_capacity(size) and mailbox_idle(mailbox))
    emit = emit or (lambda counts: print("VERIFYD_LEGACY_SWEEP",dict(counts),flush=True))
    result = Counter()
    for _ in range(MAX_PASSES):
        outstanding = 0
        unsupported = 0
        # Small uploads first; large archives run only once per scan cycle.
        for large in (False,True):
            for client,bucket in sources:
                if greetings_only and bucket != audit.GREETING_BUCKET:
                    continue
                listing = (entries(client, bucket, prefix=audit.GREETING_PREFIX)
                           if greetings_only else entries(client, bucket))
                for key,size,etag in listing:
                    if clock() >= deadline:
                        result["deadline"] += 1; emit(result); return dict(result)
                    if type(size) is not int or not 0<size<=audit.LARGE_MAX_BYTES or not etag:
                        if not large: unsupported += 1
                        continue
                    if large != (size>audit.MAX_BYTES) or ledger.seen(bucket,key,etag,size):
                        continue
                    while not ready(size):
                        if clock() >= deadline:
                            result["deadline"] += 1; emit(result); return dict(result)
                        sleep(PAUSE)
                    try:
                        verdict,digest=(audit.inspect_large_object(client,bucket,key,size,etag,mailbox)
                            if large else audit.inspect_object(client,bucket,key,size,etag,scan))
                    except Exception:
                        verdict,digest="unavailable",None
                    if verdict in ("no_detection","blocked_by_policy"):
                        ledger.save(bucket,key,etag,size,digest,verdict)
                    else:
                        outstanding+=1
                    result[verdict]+=1
                    emit(result)
                    sleep(PAUSE)
        result["last_pass_unresolved"]=outstanding
        result["unsupported"]=unsupported
        if not outstanding:
            result["finished_pass"]=1; emit(result); return dict(result)
        # Do not hot-loop through files that are changing or scanner outages.
        sleep(min(300,max(0,deadline-clock())))
    result["retry_limit"]=1;emit(result);return dict(result)

def run_cycles(run_once, *, refresh_greetings=False, sleep=time.sleep):
    """Keep the existing startup pass; opt-in subsequent passes are greetings only."""
    run_once(False)
    while refresh_greetings:
        sleep(GREETING_REFRESH_INTERVAL)
        run_once(True)


def run():
    import psycopg2
    import storage
    from trust_voice_attachments import _get_attachment_client,TRUST_VOICE_BUCKET
    from upload_scan_gate import enabled,require_bytes_scan
    from upload_scanner.quarantine_production_candidate import _mailbox
    if (os.getenv("RENDER_SERVICE_ID")!="srv-d6346v1r0fns73ec6ll0"
            or os.getenv("VERIFYD_UPLOAD_SCAN_LEGACY_R2_SWEEP")!="1"
            or os.getenv("VERIFYD_UPLOAD_SCANNER_TRANSPORT")!="r2_production"
            or not enabled(audit.FLOW)):
        raise SystemExit("explicit production archive maintenance required")
    @contextmanager
    def connect():
        db=psycopg2.connect(os.environ["DATABASE_URL"],connect_timeout=5,
                            options="-c statement_timeout=5000 -c lock_timeout=1000")
        try:
            with db: yield db
        finally: db.close()
    try: os.nice(10)
    except OSError: pass
    def run_once(greetings_only):
        # A single process across all API replicas. Standbys retry the session
        # lock after a restart so a deployment never resets recorded progress.
        deadline=time.monotonic()+MAX_RUNTIME
        while time.monotonic()<deadline:
            with connect() as lock:
                cursor=lock.cursor()
                cursor.execute("SELECT pg_try_advisory_lock(%s)", (LOCK,))
                acquired=cursor.fetchone()[0]
                lock.commit()
                if acquired:
                    docs=storage.docs_storage_target("docs-audit")
                    sources=[(storage._get_client(),storage.BUCKET),docs,
                             (_get_attachment_client(),TRUST_VOICE_BUCKET)]
                    if [b for _,b in sources]!=["verifyd-videos","verifyd-docs-private","verifyd-trust-voice-private"]:
                        raise SystemExit("archive bucket configuration mismatch")
                    ledger=audit.Ledger(connect);ledger.initialize()
                    print("VERIFYD_LEGACY_SWEEP_STARTED",flush=True)
                    sweep(sources,ledger,_mailbox("producer"),require_bytes_scan,deadline=deadline,
                          greetings_only=greetings_only)
                    return
            time.sleep(60)

    run_cycles(run_once, refresh_greetings=os.getenv("VERIFYD_LEGACY_R2_GREETING_SWEEP", "0") == "1")

if __name__=="__main__":
    try:
        run()
    except Exception as exc:
        # Never log object names, user identifiers, URLs, credentials or bytes.
        print("VERIFYD_LEGACY_SWEEP_STOPPED",type(exc).__name__,flush=True)
        raise SystemExit(1) from None
