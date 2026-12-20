"""Staging-only scanner worker for the signed validation mailbox.

Run independently of the API producer process. No app credentials, public
endpoint, file names, release operations or production bucket support.
"""
import os
import time
from upload_scanner.quarantine_gate_transport import validation_mailbox
from upload_scanner.quarantine_worker_candidate import r2_poller
from upload_scanner.staging_runtime import synthetic_scan, MAX_FIXTURE_SIZE

def run():
    if os.getenv("VERIFYD_RUN_R2_VALIDATION_WORKER") != "1":
        raise SystemExit("Explicit synthetic worker opt-in required.")
    mailbox = validation_mailbox("scanner")
    # Startup checks in the staging service refresh definitions. This
    # separately started worker also verifies its own signature readiness.
    from upload_scanner.start import refresh
    if not refresh():
        raise SystemExit("Validation signature refresh failed.")
    from upload_scanner.start import refresh_loop
    import threading
    threading.Thread(target=refresh_loop, daemon=True).start()
    poller = r2_poller(mailbox,synthetic_scan,scanner_limit=MAX_FIXTURE_SIZE)
    print("VERIFYD_VALIDATION_MAILBOX_WORKER_READY",flush=True)
    backoff=1
    while True:
        try:
            counts=poller.tick()
            if counts["considered"] and (counts["scanned"] or counts["failed"]):
                print("VERIFYD_VALIDATION_MAILBOX_TICK",counts,flush=True)
            backoff=1
        except Exception:
            # No URLs, tokens, raw errors or object identifiers.
            print("VERIFYD_VALIDATION_MAILBOX_TICK_UNAVAILABLE",flush=True)
            backoff=min(30,backoff*2)
        time.sleep(backoff)

if __name__=="__main__":
    run()
