"""Connect existing opt-in upload gates to the validation R2 mailbox.

No public gateway; no production bucket, customer data, application DB or
storage token. The existing HTTPS transport remains the default. This
adapter is deliberately gated by staging service identity AND exact
synthetic fixtures; activation in production is not supported.
"""
from __future__ import annotations

import hashlib
import hmac
import logging
import os
from pathlib import Path
import re
import tempfile
import threading
import time

from upload_scanner.quarantine_mailbox import (
    Mailbox, R2ValidationStore, Pending, Rejected, object_key,
)

_LOCK = threading.BoundedSemaphore(1)
WAIT_SECONDS = 125
POLL_SECONDS = 1.0
STAGING_SERVICES = frozenset({
    "verifyd-upload-scanner-staging", "verifyd-upload-producer-staging",
})
_HEX = re.compile(r"[0-9a-fA-F]{64}\Z")

def _key(name):
    value = os.getenv(name, "")
    if not _HEX.fullmatch(value):
        raise Rejected("invalid validation signing configuration")
    return bytes.fromhex(value)

def validation_mailbox(role):
    if (role not in ("producer", "scanner")
            or os.getenv("VERIFYD_RUN_R2_VALIDATION_TRANSPORT") != "1"
            or os.getenv("RENDER_SERVICE_NAME") not in STAGING_SERVICES):
        raise Rejected("validation environment required")
    if role == "scanner" and os.getenv("RENDER_SERVICE_NAME") != "verifyd-upload-scanner-staging":
        raise Rejected("validation scanner role required")
    prefix = "VERIFYD_VALIDATION_" + role.upper()
    store = R2ValidationStore(os.getenv("VERIFYD_VALIDATION_R2_ACCOUNT_ID", ""),
                              os.getenv(prefix + "_ACCESS_KEY", ""),
                              os.getenv(prefix + "_SECRET_KEY", ""))
    return Mailbox(store,
                   _key("VERIFYD_VALIDATION_MAILBOX_REQUEST_KEY_HEX"),
                   _key("VERIFYD_VALIDATION_MAILBOX_RESULT_KEY_HEX"))

def _fixture_only(payload):
    from upload_scanner.staging_runtime import FIXTURES, MAX_FIXTURE_SIZE
    if type(payload) is not bytes or not 0 < len(payload) <= MAX_FIXTURE_SIZE:
        raise Rejected("synthetic validation fixture required")
    known = FIXTURES.get(hashlib.sha256(payload).hexdigest())
    if known is None or not hmac.compare_digest(known, payload):
        raise Rejected("synthetic validation fixture required")

def scan_payload(payload, *, mailbox_factory=validation_mailbox,
                 clock=time.monotonic, sleep=time.sleep):
    """Return the exact gate's verdict dictionary.

    The synchronous worker lock remains held until the worker exits even when
    the caller times out or cancels its async wait. A pending, expired,
    malformed, tampered or unavailable result is never accepted.
    """
    _fixture_only(payload)
    return _scan_fixed_payload(payload,mailbox_factory=mailbox_factory,clock=clock,sleep=sleep)

def _scan_fixed_payload(payload, *, mailbox_factory, clock=time.monotonic, sleep=time.sleep,
                        on_completed=None):
    """Internal fixed-store transport; callers must enforce role and size policy."""
    if not _LOCK.acquire(blocking=False):
        raise Rejected("validation scanner busy")
    try:
        mailbox = mailbox_factory("producer")
        deadline = clock() + WAIT_SECONDS
        with tempfile.TemporaryDirectory(prefix="verifyd-gate-validation-") as folder:
            path = Path(folder) / "fixture"
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            with os.fdopen(fd, "wb") as out:
                out.write(payload)
            job = mailbox.submit(path, authorized_limit=len(payload))
        if (job.size != len(payload)
                or not hmac.compare_digest(job.sha256, hashlib.sha256(payload).hexdigest())):
            raise Rejected("validation submission mismatch")
        while clock() < deadline:
            try:
                verdict = mailbox.verdict(job)
            except Pending:
                sleep(min(POLL_SECONDS, max(0, deadline-clock())))
                continue
            if clock() >= deadline:
                raise Rejected("validation result deadline")
            result = {"status":verdict, "sha256":job.sha256, "byte_size":job.size}
            if on_completed is not None:
                try:
                    on_completed(mailbox, job)
                except Exception:
                    # No exception details or identifiers. Expiration remains
                    # the fail-safe for an unavailable cleanup connection.
                    logging.getLogger(__name__).warning(
                        "Upload security temporary copy cleanup deferred")
            return result
        raise Rejected("validation result deadline")
        # Unknown, incomplete or orphaned jobs expire via bucket lifecycle.
        # Do not delete a request while its scanner may still be processing.
    finally:
        _LOCK.release()
