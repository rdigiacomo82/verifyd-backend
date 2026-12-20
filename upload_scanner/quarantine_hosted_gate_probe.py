"""One-shot hosted synthetic gate check, two credential-separated processes.

Run ONLY on existing private staging scanner. Both subprocesses use the
validation bucket but see only their role's credential environment. No
backend DB, user files, production keys or public endpoint. The two roles
are processes in a single staging container, not separate Render services.
"""
import asyncio
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

from upload_scanner.quarantine_gate_transport import validation_mailbox, scan_payload
from upload_scanner.quarantine_mailbox import BUCKET, object_key, Rejected
from upload_scanner.quarantine_worker_candidate import r2_poller
from upload_scanner.staging_runtime import BENIGN, EICAR, synthetic_scan, MAX_FIXTURE_SIZE

OTHER_BUCKETS = ("verifyd-docs-private", "verifyd-trust-voice-private",
                 "verifyd-videos", "verifyd-upload-quarantine-production")
FLOWS = ("CIRCLE_ATTACHMENT","CLASSROOM_QUARANTINE","SAFETY_ROSTER_DOCUMENT")

def check_scope(mailbox):
    from botocore.exceptions import ClientError
    client=mailbox.store.client
    prefix="scope-probe/"+secrets.token_hex(16)+"/"
    client.list_objects_v2(Bucket=BUCKET,Prefix=prefix,MaxKeys=1)
    for bucket in OTHER_BUCKETS:
        try:
            client.list_objects_v2(Bucket=bucket,Prefix=prefix,MaxKeys=1)
        except ClientError as exc:
            if exc.response.get("ResponseMetadata",{}).get("HTTPStatusCode")!=403:
                raise Rejected("unexpected scope test response") from None
        else:
            raise Rejected("validation credential can access unrelated bucket")

def worker():
    if any(k.startswith("VERIFYD_VALIDATION_PRODUCER_") for k in os.environ):
        raise Rejected("producer credential present in scanner")
    mailbox=validation_mailbox("scanner")
    check_scope(mailbox)
    print("VERIFYD_HOSTED_GATE_SCANNER_SCOPE_PASS",flush=True)
    poller=r2_poller(mailbox,synthetic_scan,scanner_limit=MAX_FIXTURE_SIZE)
    while True:
        counts=poller.tick()
        if counts["scanned"]:
            print("VERIFYD_HOSTED_GATE_SCANNER_VERDICTS",counts["scanned"],flush=True)
        time.sleep(1)

async def producer():
    if any(k.startswith("VERIFYD_VALIDATION_SCANNER_") for k in os.environ):
        raise Rejected("scanner credential present in producer")
    import upload_scan_gate as gate
    from fastapi import HTTPException
    mailbox=validation_mailbox("producer")
    check_scope(mailbox)
    print("VERIFYD_HOSTED_GATE_PRODUCER_SCOPE_PASS",flush=True)
    known_jobs=[]
    original_submit=mailbox.submit
    def record(*args,**kwargs):
        job=original_submit(*args,**kwargs)
        known_jobs.append(job)
        return job
    mailbox.submit=record
    cleanup_ok=True
    try:
        def bridge(payload):
            return scan_payload(payload,mailbox_factory=lambda role:mailbox)
        with patch("upload_scanner.quarantine_gate_transport.scan_payload",side_effect=bridge):
            for flow in FLOWS:
                os.environ["VERIFYD_UPLOAD_SCAN_"+flow]="1"
                try:
                    if flow=="CIRCLE_ATTACHMENT":
                        with tempfile.TemporaryDirectory() as folder:
                            path=Path(folder)/"fixture"
                            path.write_bytes(BENIGN);path.chmod(0o600)
                            assert await gate.require_path_scan(flow,path)
                            path.write_bytes(EICAR)
                            try:
                                await gate.require_path_scan(flow,path,discard_on_error=True)
                            except HTTPException as exc:
                                assert exc.status_code==422 and not path.exists()
                            else: raise Rejected("test signature accepted")
                    else:
                        assert await gate.require_bytes_scan(flow,BENIGN)
                        try:
                            await gate.require_bytes_scan(flow,EICAR)
                        except HTTPException as exc:
                            assert exc.status_code==422
                        else: raise Rejected("test signature accepted")
                finally:
                    os.environ.pop("VERIFYD_UPLOAD_SCAN_"+flow,None)
                print("VERIFYD_HOSTED_GATE_FLOW_PASS",flow,flush=True)
    finally:
        # Delete only completed exact jobs made by this invocation. Pending
        # objects remain in isolated storage for the 24-hour bucket lifecycle.
        for job in known_jobs:
            try:
                mailbox.verdict(job)
                for kind in ("payload","request","result"):
                    mailbox.store.client.delete_object(Bucket=BUCKET,Key=object_key(job.job_id,kind))
            except Exception:
                cleanup_ok=False
        print("VERIFYD_HOSTED_GATE_CLEANUP", "PASS" if cleanup_ok else "LIFECYCLE_FALLBACK",flush=True)
    if not cleanup_ok:
        raise Rejected("synthetic cleanup not confirmed")

def orchestrate():
    if os.getenv("VERIFYD_RUN_R2_HOSTED_GATE_PROBE")!="1":
        raise Rejected("explicit probe opt-in required")
    if os.getenv("RENDER_SERVICE_NAME")!="verifyd-upload-scanner-staging":
        raise Rejected("private staging scanner required")
    if (os.environ["VERIFYD_VALIDATION_PRODUCER_ACCESS_KEY"]==os.environ["VERIFYD_VALIDATION_SCANNER_ACCESS_KEY"]
        or os.environ["VERIFYD_VALIDATION_PRODUCER_SECRET_KEY"]==os.environ["VERIFYD_VALIDATION_SCANNER_SECRET_KEY"]):
        raise Rejected("separate scoped credentials required")
    common={k:os.environ[k] for k in ("PATH","HOME","LANG") if k in os.environ}
    common.update({
        "RENDER_SERVICE_NAME":"verifyd-upload-scanner-staging",
        "VERIFYD_RUN_R2_VALIDATION_TRANSPORT":"1",
        "VERIFYD_UPLOAD_SCANNER_TRANSPORT":"r2_validation",
        "VERIFYD_VALIDATION_R2_ACCOUNT_ID":os.environ["VERIFYD_VALIDATION_R2_ACCOUNT_ID"],
        "VERIFYD_VALIDATION_MAILBOX_REQUEST_KEY_HEX":secrets.token_hex(32),
        "VERIFYD_VALIDATION_MAILBOX_RESULT_KEY_HEX":secrets.token_hex(32),
        "PYTHONDONTWRITEBYTECODE":"1",
    })
    def env(role):
        result=dict(common)
        for suffix in ("ACCESS_KEY","SECRET_KEY"):
            k="VERIFYD_VALIDATION_"+role.upper()+"_"+suffix
            result[k]=os.environ[k]
        return result
    base=[sys.executable,"-m","upload_scanner.quarantine_hosted_gate_probe"]
    scanner=subprocess.Popen(base+["scanner"],env=env("scanner"))
    try:
        subprocess.run(base+["producer"],env=env("producer"),check=True,timeout=480)
    finally:
        scanner.terminate()
        try: scanner.wait(timeout=10)
        except subprocess.TimeoutExpired:
            scanner.kill();scanner.wait(timeout=10)
    print("VERIFYD_HOSTED_GATE_ROUNDTRIP_PASS",flush=True)

if __name__=="__main__":
    try:
        # Child roles are never run on a production service.
        if os.getenv("RENDER_SERVICE_NAME")!="verifyd-upload-scanner-staging":
            raise Rejected("private staging scanner required")
        if sys.argv[1:]==["scanner"]:worker()
        elif sys.argv[1:]==["producer"]:asyncio.run(producer())
        elif not sys.argv[1:]:orchestrate()
        else:raise Rejected("invalid probe role")
    except Exception as exc:
        print("VERIFYD_HOSTED_GATE_FAIL",type(exc).__name__,flush=True)
        raise SystemExit(1) from None
