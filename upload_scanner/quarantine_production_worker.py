"""Dormant dedicated production worker candidate. Never run on the app API.

No application credentials, database access, file release or scan HTTP
endpoint. Reads only authenticated requests through the dedicated fixed R2
bucket and emits signed verdicts. Optional private liveness listener has no
upload route. This image is not deployed by this change.
"""
import os
from pathlib import Path
import secrets
import subprocess
import tempfile
import threading
import time

from upload_scanner.quarantine_mailbox import PRODUCTION_BUCKET, Rejected
from upload_scanner.quarantine_production_candidate import _mailbox, ENGINE_LIMIT
from upload_scanner.quarantine_worker_candidate import _fixed_r2_poller
from upload_scanner.service import scan_file, scan_file_large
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
    from botocore.exceptions import ClientError
    try:
        mailbox=_mailbox("scanner")
    except Rejected as exc:
        # Only fixed, known messages: never print exception content, keys,
        # response bodies, user paths, or account identifiers.
        reasons={
            "production mailbox not explicitly configured":"not_enabled",
            "production service identity mismatch":"identity_mismatch",
            "other role credential configured":"opposite_role_present",
            "validation credential configured in production":"validation_role_present",
            "invalid production signing configuration":"signing_key_format",
            "separate mailbox keys required":"signing_keys_equal",
            "invalid fixed storage configuration":"storage_configuration",
        }
        print("VERIFYD_PRODUCTION_SCANNER_CONFIG_REJECTED",reasons.get(str(exc),"unknown_configuration"),flush=True)
        raise
    print("VERIFYD_PRODUCTION_SCANNER_CONFIG_PASS",flush=True)
    try:
        check_scope(mailbox)
    except ClientError as exc:
        status=exc.response.get("ResponseMetadata",{}).get("HTTPStatusCode")
        print("VERIFYD_PRODUCTION_SCANNER_STORAGE_HTTP",status if type(status) is int else "unknown",flush=True)
        raise
    except Rejected:
        print("VERIFYD_PRODUCTION_SCANNER_SCOPE_REJECTED",flush=True)
        raise
    print("VERIFYD_PRODUCTION_SCANNER_SCOPE_PASS",flush=True)
    try:
        validate_engine()
    except Rejected:
        print("VERIFYD_PRODUCTION_SCANNER_ENGINE_REJECTED",flush=True)
        raise
    # Dormant until capacity and queue consumer rollout are explicitly verified.
    # The original small-file transport and HTTP service retain their limits.
    large_mode = os.getenv("VERIFYD_PRODUCTION_SCANNER_LARGE_FILES", "0")
    if large_mode not in ("0", "1"):
        raise Rejected("invalid large scanner configuration")
    from upload_scanner.ready_scan import ReadyScan
    ready = ReadyScan()
    enabled = os.getenv("VERIFYD_READY_SCAN", "1") == "1"
    if enabled:
        try:
            with tempfile.TemporaryDirectory(prefix="verifyd-ready-") as folder:
                fixture = Path(folder) / "fixture"
                for data, expected in ((BENIGN, "no_detection"), (EICAR, "blocked")):
                    fixture.write_bytes(data)
                    fixture.chmod(0o600)
                    ready.prepare()
                    if ready.scan(fixture) != expected:
                        raise Rejected("preload check failed")
            print("VERIFYD_ISOLATED_PRELOAD_TESTS_PASS", flush=True)
        except Exception:
            ready.close()
            enabled = False
            print("VERIFYD_PRELOAD_DISABLED_USING_STANDARD_SCAN", flush=True)

    def replenish():
        nonlocal enabled
        if enabled:
            try:
                ready.prepare()
            except Exception:
                ready.close()
                enabled = False
                print("VERIFYD_PRELOAD_UNAVAILABLE", flush=True)

    def scan_candidate(path):
        if path.stat().st_size > ENGINE_LIMIT:
            ready.close()
            return scan_file_large(path) if large_mode == "1" else "inconclusive"
        if enabled and ready.proc is not None:
            path.chmod(0o600)
            start = time.monotonic()
            try:
                result = ready.scan(path)
            except (OSError, subprocess.SubprocessError):
                return "inconclusive"
            print("VERIFYD_ISOLATED_SCAN_MS", int((time.monotonic()-start)*1000), flush=True)
            if result in ("blocked", "no_detection"):
                return result
            # Stale preloads must pass a fresh full scan. Never reinterpret
            # a missing verdict, and never retry a positive detection.
            print("VERIFYD_STANDARD_SCAN_REQUIRED", flush=True)
        return scan_file(path)
    poller=_fixed_r2_poller(mailbox,scan_candidate,
                           scanner_limit=500*1024*1024 if large_mode == "1" else ENGINE_LIMIT)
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
            replenish()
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

