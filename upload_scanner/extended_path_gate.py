"""Reviewed opt-in pre-parser path scanning for previously unguarded routes.

This never changes application plan limits. Whole-file inspection uses the
production private mailbox, not the legacy in-memory 32 MiB byte transport.
The separately configured large mode remains bounded by the validated 500 MiB
scanner limit. Unsupported files are explicitly counted, never called clean.
"""
from __future__ import annotations
import hashlib
import hmac
import logging
import os
import threading
import time
from fastapi import HTTPException
from upload_scanner.quarantine_mailbox import private_source, Pending

MIB=1024*1024
SMALL=32*MIB
LARGE=500*MIB
FLOWS=frozenset({"VIDEO","PHOTO","AUDIO","DOCS_BULK","TRUST_MAIL","DOCUMENT","WIDGET_VIDEO","VERIFY_SEAL"})
BUSY=threading.BoundedSemaphore(1)
LOG=logging.getLogger(__name__)
# Spend the first four reads near scan completion instead of issuing a
# result GET immediately after submitting the full video.
VIDEO_READ_TIMES=(2.0,3.3,4.7,6.0)
# Replace the early 2s read on larger videos with a check between 4.7
# and 6s. Same four-read budget and unchanged long-job backoff.
VIDEO_LATER_READ_TIMES=(3.3,4.7,5.35,6.0)
# Larger videos can finish just after the 5.35s read. Shift that existing
# read slightly later without adding polls or reducing the 0.5s minimum gap.
VIDEO_UPPER_READ_TIMES=(3.3,4.7,5.5,6.0)
# Full scans in the 24–32 MiB band have taken at least 5.454s to report.
# Remove two speculative GETs and place the first one just after that
# observed completion. The minimum post-response gap and backoff still apply.
VIDEO_UPPER_QUIET_TIMES=(5.46,6.0)
# Reuse the first three reads for small media. An immediate request
# normally precedes pickup. Preserve the 4s and subsequent retry schedule.
VIDEO_SMALL_READ_TIMES=(1.55,2.65,4.0)

def selected(flow):
    return flow in FLOWS and os.getenv("VERIFYD_UPLOAD_SCAN_EXTENDED_PATHS","0")=="1"

def limit():
    return LARGE if os.getenv("VERIFYD_UPLOAD_SCAN_EXTENDED_LARGE","0")=="1" else SMALL

def digest_file(path, expected_size):
    with private_source(path) as (f,size):
        if size!=expected_size:
            raise ValueError("private upload changed")
        return hashlib.file_digest(f,"sha256").hexdigest()

def _private_identity(path):
    with private_source(path) as (f, size):
        info = os.fstat(f.fileno())
        return info.st_dev, info.st_ino, size, info.st_mtime_ns, info.st_ctime_ns

def _cleanup(mailbox, job_id):
    # Best effort, as before. This only deletes the completed job's private
    # copies. Remove the request first, then the payload and result. Never
    # retry or publish here. The store waits for both deletes before returning.
    try:
        mailbox.store.cleanup_completed_job(job_id)
    except Exception:
        pass

def inspect(path, *, mailbox_factory=None, clock=time.monotonic, sleep=time.sleep, video=False):
    """Authenticate the scan verdict and bind it to the exact private source."""
    if mailbox_factory is None:
        from upload_scanner.quarantine_production_candidate import _mailbox
        if video and os.getenv("VERIFYD_VIDEO_TRANSFER_FAST","1")=="1":
            mailbox_factory=lambda:_mailbox("producer", reuse_store=True)
        else:
            mailbox_factory=lambda:_mailbox("producer")
    start=clock()
    mailbox=mailbox_factory()
    prepared=clock()
    job=mailbox.submit(path,authorized_limit=limit())
    submitted=clock()
    deadline=submitted+290
    fast=video and os.getenv("VERIFYD_VIDEO_FAST_POLL","1")=="1"
    slots=()
    if fast and 8*MIB <= job.size <= SMALL:
        later=(job.size >= 16*MIB and os.getenv("VERIFYD_VIDEO_LATER_POLL","1")=="1")
        times=VIDEO_LATER_READ_TIMES if later else VIDEO_READ_TIMES
        if later and job.size >= 24*MIB and os.getenv("VERIFYD_VIDEO_UPPER_POLL","1")=="1":
            times=VIDEO_UPPER_READ_TIMES
            if os.getenv("VERIFYD_VIDEO_SCAN_QUIET_START","1")=="1":
                times=VIDEO_UPPER_QUIET_TIMES
        slots=tuple(submitted+t for t in times)
        sleep(max(0,slots[0]-clock()))
    elif (fast and 64*1024 <= job.size <= 2*MIB
          and os.getenv("VERIFYD_VIDEO_SMALL_POLL","1")=="1"):
        slots=tuple(submitted+t for t in VIDEO_SMALL_READ_TIMES)
        sleep(max(0,slots[0]-clock()))
    polls=0
    while clock()<deadline and polls<145:
        try:
            polls+=1
            verdict=mailbox.verdict(job)
            received=clock()
            break
        except Pending:
            now=clock()
            # Concentrate reads around normal completion. Back off for longer
            # jobs, retaining the 290s deadline and the original poll budget.
            elapsed=now-submitted
            interval=2
            if polls < len(slots) and now < slots[-1]:
                # Skip missed slots after slow reads. Never poll in a burst.
                target=next(t for t in slots[polls:] if t>now)
                interval=max(0.5,target-now)
            elif fast:
                if 6 <= elapsed < 16:
                    interval=0.5
                elif elapsed >= 30:
                    interval=2.5
            sleep(min(interval,max(0,deadline-now)))
    else:
        raise ValueError("inspection deadline")
    cleaner = None
    try:
        if video and received>=deadline:
            raise ValueError("inspection deadline")
        if verdict not in {"no_detection","blocked"}:
            raise ValueError("inspection inconclusive")
        # Only after a signed final verdict. Hide the last local file pass
        # behind existing remote deletes, inside the same admission slot.
        if (video and 8*MIB <= job.size <= SMALL and
                os.getenv("VERIFYD_VIDEO_SCAN_OVERLAP","1") == "1"):
            before = _private_identity(path)
            try:
                task = threading.Thread(target=_cleanup, args=(mailbox, job.job_id),
                                        name="video-scan-cleanup")
                task.start()
                cleaner = task
            except (OSError, RuntimeError):
                pass  # No thread available. Keep serial cleanup.
        if not hmac.compare_digest(digest_file(path,job.size),job.sha256):
            raise ValueError("private upload changed")
    finally:
        checked=clock()
        if cleaner is None:
            _cleanup(mailbox, job.job_id)
        else:
            cleaner.join()
        if video:
            # The first API request can precede the worker logging setup.
            # cleanup_ms is time still waiting for cleanup after the digest.
            logging.getLogger("uvicorn.error").info(
                "Video scan submit_ms=%d wait_ms=%d check_ms=%d cleanup_ms=%d polls=%d "
                "setup_ms=%d transfer_ms=%d overlap=%s",
                1000*(submitted-start),1000*(received-submitted),
                1000*(checked-received),1000*(clock()-checked),polls,
                1000*(prepared-start),1000*(submitted-prepared), cleaner is not None)
    if cleaner is not None and _private_identity(path) != before:
        raise ValueError("private upload changed")
    return verdict

def require(flow,path):
    """Invoked only within the existing route, before any content parsing."""
    from upload_scan_gate import _error
    if not selected(flow):
        return False
    try:
        with private_source(path) as (_,size):
            if size<=0: raise ValueError("empty upload")
        if size>limit():
            LOG.warning("Uninspected upload above verified extended scan ceiling flow=%s",flow)
            return False
        if os.getenv("VERIFYD_UPLOAD_SCANNER_TRANSPORT")!="r2_production":
            raise ValueError("private scanner not configured")
        if not BUSY.acquire(blocking=False):
            raise _error("upload_scan_unavailable",503)
        try:
            verdict=inspect(path, video=True) if flow=="VIDEO" else inspect(path)
            if verdict=="blocked":
                raise _error("upload_scan_blocked",422)
            if verdict!="no_detection":
                raise ValueError("inspection inconclusive")
            return True
        finally:
            BUSY.release()
    except HTTPException:
        raise
    except Exception:
        LOG.warning("Extended upload inspection unavailable flow=%s",flow)
        raise _error("upload_scan_unavailable",503) from None
