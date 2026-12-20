"""Deferred, owner-bound scan handoff for existing queued verification uploads.

Dormant candidate. The API only enqueues a signed descriptor, never releases
the upload to application storage before an authenticated clean verdict.
A later worker calls the original application processor with its existing
storage reference. Requires independently scoped per-job read-only access, public proof pins and a capacity-tested scanner before any live switch is enabled.

This adapter deliberately covers only flows whose full existing subscription
range fits the 500 MiB validated engine envelope. Video/widget/bulk ZIP accept
2 GiB and cannot use this candidate. No external email or legacy release.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import hmac
import os
import re
import tempfile
import time
from pathlib import Path

from upload_scanner.quarantine_mailbox import (
    Job, Mailbox, Pending, Rejected, R2ProductionStore, signed, opened,
)

MIB = 1024 * 1024
LIMITS = {"PHOTO": 200*MIB, "AUDIO": 500*MIB,
          "DOCUMENT": 250*MIB, "TRUST_MAIL": 250*MIB}
FUNCTIONS = {
    "PHOTO": "process_photo_upload_job",
    "AUDIO": "process_audio_upload_job",
    "DOCUMENT": "process_document_upload_job",
    "TRUST_MAIL": "process_trust_mail_job",
}
CONSUMERS = {
    # Render keeps the original internal service name after a display rename.
    # Match the immutable ID AND either verified alias; no wildcard.
    "srv-d6jnn0ftskes73arldc0": frozenset({"verifyd-backend worker", "verifyd-backend-3asv"}),
    "srv-d8bjb9beo5us738npm4g": frozenset({"verifyd-backend-docker-workder"}),
}
DOMAIN = b"queued-upload-v1"
WAIT_SECONDS = 300

def selected(function_name):
    flow = next((flow for flow,name in FUNCTIONS.items() if name == function_name), None)
    if flow is None:
        return None
    mode = os.getenv("VERIFYD_QUEUE_QUARANTINE_" + flow, "0")
    if mode not in ("0", "1"):
        raise Rejected("invalid queued upload configuration")
    return flow if mode == "1" else None

def _text_digest(value):
    if not isinstance(value, str) or not 0 < len(value) <= 512:
        raise Rejected("invalid queue identity")
    return hashlib.sha256(value.encode("utf-8")).hexdigest()

def make_handoff(mailbox, path, *, flow, job_id, owner, filename, suppress_email):
    """After existing API authorization/quota/size checks; no user-chosen scope."""
    if flow not in LIMITS or type(suppress_email) is not bool:
        raise Rejected("invalid queued upload flow")
    binding = {"flow": flow, "job_id": _text_digest(job_id),
               "owner": _text_digest(owner), "filename": _text_digest(filename),
               "suppress_email": suppress_email}
    job = mailbox.submit(path, authorized_limit=LIMITS[flow])
    return signed({"job": asdict(job), "binding": binding},
                  mailbox.request_key, DOMAIN).decode("ascii")

def verify_handoff(mailbox, descriptor, *, job_id, owner, filename, suppress_email):
    if not isinstance(descriptor, str) or len(descriptor) > 4096:
        raise Rejected("invalid queued upload descriptor")
    try:
        value = opened(descriptor.encode("ascii"), mailbox.request_key, DOMAIN)
        if set(value) != {"job", "binding"}:
            raise Rejected("invalid queued upload descriptor")
        binding = value["binding"]
        flow = binding["flow"]
        expected = {"flow": flow, "job_id": _text_digest(job_id),
                    "owner": _text_digest(owner), "filename": _text_digest(filename),
                    "suppress_email": suppress_email}
        if (flow not in LIMITS or type(suppress_email) is not bool
                or binding != expected or type(binding["suppress_email"]) is not bool):
            raise Rejected("queued upload binding mismatch")
        job = Job(**value["job"])
        job.validate(int(mailbox.clock()))
        if job.size > LIMITS[flow]:
            raise Rejected("queued upload limit exceeded")
        return flow, job
    except (KeyError, TypeError, UnicodeError):
        raise Rejected("invalid queued upload descriptor") from None

DELEGATED_MARKER = "delegated-v1"
DELEGATED_PREFIX = "verifyd:queued-quarantine:v1:"

def delegation_enabled():
    mode=os.getenv("VERIFYD_QUEUE_QUARANTINE_DELEGATED","0")
    if mode not in ("0","1"): raise Rejected("invalid delegated queue configuration")
    return mode=="1"

def descriptor_key(job_id):
    return DELEGATED_PREFIX+_text_digest(job_id)

def _binding(flow,job_id,owner,filename,suppress_email):
    if flow not in LIMITS or type(suppress_email) is not bool: raise Rejected("invalid queue binding")
    return {"flow":flow,"job_id":_text_digest(job_id),"owner":_text_digest(owner),
            "filename":_text_digest(filename),"suppress_email":suppress_email}

def create_delegated_descriptor(mailbox,path,*,flow,job_id,owner,filename,suppress_email,mint_func=None):
    from upload_scanner.quarantine_delegation import mint,sign_handoff
    binding=_binding(flow,job_id,owner,filename,suppress_email)
    job=mailbox.submit(path,authorized_limit=LIMITS[flow],delegated=True)
    credential=(mint_func or mint)(job)
    return sign_handoff(mailbox.request_key,{"job":asdict(job),"binding":binding,"credential":credential})

def parse_delegated_descriptor(blob,public,*,job_id,owner,filename,suppress_email,now=None):
    from upload_scanner.quarantine_delegation import open_handoff,validate_credential
    value=open_handoff(blob,public)
    try:
        if set(value)!={"job","binding","credential"}: raise ValueError()
        binding=value["binding"];flow=binding["flow"]
        if binding!=_binding(flow,job_id,owner,filename,suppress_email): raise ValueError()
        job=Job(**value["job"]);now=int(time.time()) if now is None else now
        job.validate(now)
        if job.size>LIMITS[flow]: raise ValueError()
        validate_credential(job,value["credential"],now=now)
        return flow,job,value["credential"]
    except Exception:
        raise Rejected("invalid delegated queue binding") from None

def _delegated_consumer():
    allowed_names=CONSUMERS.get(os.getenv("RENDER_SERVICE_ID"),frozenset())
    if os.getenv("VERIFYD_QUEUE_QUARANTINE_CONSUMER")!="1" or os.getenv("RENDER_SERVICE_NAME") not in allowed_names:
        raise Rejected("delegated consumer identity mismatch")
    if any(os.getenv("VERIFYD_PRODUCTION_"+role+"_"+suffix)
           for role in ("PRODUCER","SCANNER","CONSUMER") for suffix in ("ACCESS_KEY","SECRET_KEY")):
        raise Rejected("permanent quarantine credential not permitted")
    if any(os.getenv("VERIFYD_PRODUCTION_MAILBOX_"+role+"_KEY_HEX") for role in ("REQUEST","RESULT")):
        raise Rejected("permanent mailbox secret not permitted")
    from upload_scanner.quarantine_delegation import HEX64
    pubkeys=tuple(os.getenv("VERIFYD_QUEUE_QUARANTINE_"+role+"_PUBLIC_HEX","") for role in ("REQUEST","RESULT"))
    if any(not HEX64.fullmatch(k) for k in pubkeys) or pubkeys[0]==pubkeys[1]:
        raise Rejected("missing pinned public verification keys")
    return pubkeys

def prepare_delegated_reference(blob,*,job_id,owner,filename,suppress_email,stage):
    from upload_scanner.quarantine_delegation import PublicVerifier,ScopedReadStore
    request_pub,result_pub=_delegated_consumer()
    flow,job,credential=parse_delegated_descriptor(blob,request_pub,
        job_id=job_id,owner=owner,filename=filename,suppress_email=suppress_email)
    verifier=PublicVerifier(ScopedReadStore(job,credential),result_pub)
    await_clean(verifier,job)
    with verifier.verified_snapshot(job) as inspected, tempfile.TemporaryDirectory(prefix="verifyd-admitted-") as directory:
        path=Path(directory)/"admitted"
        fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
        with os.fdopen(fd,"wb") as target:
            from upload_scanner.quarantine_mailbox import copy_checked
            digest=copy_checked(inspected,target,job.size)
        if not hmac.compare_digest(digest,job.sha256): raise Rejected("admitted snapshot mismatch")
        ref=stage(job_id,str(path),filename)
        if not isinstance(ref,str) or not ref: raise Rejected("existing private storage unavailable")
    return flow,"r2:"+ref,job

def await_clean(mailbox, job, *, clock=time.monotonic, sleep=time.sleep):
    deadline = clock() + WAIT_SECONDS
    while clock() < deadline:
        try:
            status = mailbox.verdict(job)
        except Pending:
            sleep(min(2.0, max(0, deadline-clock())))
            continue
        if status == "blocked":
            raise Rejected("upload blocked")
        if status != "no_detection":
            raise Rejected("upload scan inconclusive")
        return
    raise Rejected("upload scan deadline")

def prepare_existing_reference(mailbox, descriptor, *, job_id, owner, filename,
                               suppress_email, stage, wait=await_clean):
    """Stage exact verified bytes, then invoke the existing processor.

    stage is a fixed server-side callback, never queue data.
    Only synthetic tests inject alternative functions. No parsing is
    performed here, nor is an app/customer filename used as a local path.
    """
    flow, job = verify_handoff(mailbox, descriptor, job_id=job_id, owner=owner,
                               filename=filename, suppress_email=suppress_email)
    wait(mailbox, job)
    # verified_snapshot checks authenticated verdict and complete digest.
    with mailbox.verified_snapshot(job) as inspected, tempfile.TemporaryDirectory(
            prefix="verifyd-admitted-") as directory:
        path = Path(directory) / "admitted"
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "wb") as target:
            from upload_scanner.quarantine_mailbox import copy_checked
            digest = copy_checked(inspected, target, job.size)
        if not hmac.compare_digest(digest, job.sha256):
            raise Rejected("admitted snapshot mismatch")
        ref = stage(job_id, str(path), filename)
        if not isinstance(ref, str) or not ref:
            raise Rejected("existing private storage unavailable")
    return flow, "r2:" + ref, job

def cleanup_completed(mailbox, job):
    # Only after the existing processor returns. The fixed engine store
    # limits deletion to the three exact quarantine job keys.
    try:
        cleanup = getattr(mailbox.store, "cleanup_completed_job", None)
        if cleanup is not None:
            cleanup(job.job_id)
    except Exception:
        import logging
        logging.getLogger(__name__).warning("Queued upload temporary copy cleanup deferred")

def process_quarantine_upload_job(descriptor, filename, owner, suppress_email=False):
    """RQ entry point, invoked in the original job; no new public API."""
    from rq import get_current_job
    from queue_helper import _try_store_file_in_r2
    import worker
    job = get_current_job()
    if job is None:
        raise Rejected("missing current queue job")
    def process(flow, ref, filename, owner, suppress):
        return getattr(worker, FUNCTIONS[flow])(ref, filename, owner, suppress)
    try:
        if descriptor != DELEGATED_MARKER:
            raise Rejected("delegated descriptor required")
        from queue_helper import _get_redis
        redis=_get_redis()
        blob=redis.get(descriptor_key(job.id))
        flow,ref,admitted=prepare_delegated_reference(blob,job_id=job.id,owner=owner,
            filename=filename,suppress_email=suppress_email,stage=_try_store_file_in_r2)
    except Exception:
        # Never report success or publish an unverified original on failure.
        # Keep the existing job-status API shape; fail only this upload.
        result = {"status":"error", "job_status":"error", "job_state":"error",
                  "error":"Upload did not pass security inspection. Please retry or use a different file."}
        worker._store_result(worker._get_redis(), job.id, result)
        return result

    # Processor errors and billing/result behavior remain its own. Do not
    # overwrite a completed application result if downstream processing fails.
    result = process(flow, ref, filename, owner, suppress_email)
    # No permanent R2 delete credential is supplied to the worker. Bucket
    # lifecycle expires the private snapshot and the Redis descriptor.
    try: redis.delete(descriptor_key(job.id))
    except Exception: pass
    return result
