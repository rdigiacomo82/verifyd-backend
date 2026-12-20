"""Dormant dedicated production worker candidate. Never run on the app API.

No application credentials, database access, file release or scan HTTP
endpoint. Reads only authenticated requests through the dedicated fixed R2
bucket and emits signed verdicts. Optional private liveness listener has no
upload route. This image is not deployed by this change.
"""
import os
from pathlib import Path
import secrets
import tempfile
import threading
import time

from upload_scanner.quarantine_mailbox import PRODUCTION_BUCKET, Rejected
from upload_scanner.quarantine_production_candidate import _mailbox, ENGINE_LIMIT
from upload_scanner.quarantine_worker_candidate import _fixed_r2_poller
from upload_scanner.service import scan_file
from upload_scanner.staging_runtime import BENIGN, EICAR
from upload_scanner.start import refresh, refresh_loop

OTHER_BUCKETS = ("verifyd-docs-private","verifyd-trust-voice-private",
                 "verifyd-videos","verifyd-upload-quarantine-validation")

def check_scope(mailbox):
    from botocore.exceptions import ClientError
    client=mailbox.store.client
    prefix="scope-probe/"+secrets.token_hex(16)+"/"
    client.list_objects_v2(Bucket=PRODUCTION_BUCKET,Prefix=prefix,MaxKeys=1)
    for bucket in OTHER_BUCKETS:
        try:
            client.list_objects_v2(Bucket=bucket,Prefix=prefix,MaxKeys=1)
        except ClientError as exc:
            if exc.response.get("ResponseMetadata",{}).get("HTTPStatusCode")!=403:
                raise Rejected("unexpected scanner permission response") from None
        else:
            raise Rejected("scanner credentials not restricted to quarantine")

def validate_engine():
    if not refresh():
        raise Rejected("signature initialization failed")
    with tempfile.TemporaryDirectory(prefix="verifyd-prod-engine-check-") as folder:
        path=Path(folder)/"fixture"
        path.write_bytes(BENIGN);path.chmod(0o600)
        if scan_file(path)!="no_detection":
            raise Rejected("benign readiness failed")
        path.write_bytes(EICAR)
        if scan_file(path)!="blocked":
            raise Rejected("detection readiness failed")

def main():
    mailbox=_mailbox("scanner")
    check_scope(mailbox)
    validate_engine()
    poller=_fixed_r2_poller(mailbox,scan_file,scanner_limit=ENGINE_LIMIT)
    threading.Thread(target=refresh_loop,daemon=True).start()
    # Background worker is preferred. A private service can use this
    # health-only listener (no upload route, no public gateway).
    mode=os.getenv("VERIFYD_PRODUCTION_SCANNER_PRIVATE_HEALTH","0")
    if mode not in ("0","1"):
        raise Rejected("invalid private health configuration")
    if mode=="1":
        import uvicorn
        from fastapi import FastAPI
        app=FastAPI(docs_url=None,redoc_url=None,openapi_url=None)
        @app.get("/health")
        def health():
            return {"status":"alive"}
        threading.Thread(target=lambda:uvicorn.run(app,host="0.0.0.0",
            port=int(os.getenv("PORT","10000")),access_log=False,workers=1),
            daemon=True).start()
    print("VERIFYD_PRODUCTION_SCANNER_ENGINE_READY",flush=True)
    backoff=1
    while True:
        try:
            counts=poller.tick()
            if counts["scanned"] or counts["failed"]:
                print("VERIFYD_PRODUCTION_MAILBOX_TICK",counts,flush=True)
            backoff=1
        except Exception:
            print("VERIFYD_PRODUCTION_MAILBOX_UNAVAILABLE",flush=True)
            backoff=min(backoff*2,30)
        time.sleep(backoff)

if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        print("VERIFYD_PRODUCTION_SCANNER_STARTUP_FAILED",type(exc).__name__,flush=True)
        raise SystemExit(1) from None
