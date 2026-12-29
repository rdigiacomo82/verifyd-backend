"""Dormant production mailbox transport candidate for bounded existing lanes.

No service creation, live flags, secrets, migration or application release.
Only five existing byte-upload routes have reviewed maxima below the engine
cap. Larger or asynchronous routes MUST remain disabled until separately
implemented and capacity-tested. Never set production flags on a staging
service or before credential, engine and latency validation.
"""
import os
import re
from functools import lru_cache
from upload_scanner.quarantine_mailbox import Mailbox, R2ProductionStore, Rejected
from upload_scanner.quarantine_gate_transport import _scan_fixed_payload
from upload_scanner.quarantine_worker_candidate import _fixed_r2_poller

MIB=1024*1024
# The existing application code remains the authority for type, length, access,
# quota and release. These limits mirror its existing maxima, never lower them.
ELIGIBLE_LIMITS = {
    "PROFILE_MEDIA":3*MIB,
    "VOICEMAIL_GREETING":3*MIB,
    "CLASSROOM_QUARANTINE":8*MIB,
    "SAFETY_ROSTER_DOCUMENT":3_000_000,
    "CIRCLE_EMAIL":8*MIB,
    # Existing direct messaging defaults to 25 MiB. Operators must not
    # activate this lane if the configured application maximum exceeds 32 MiB.
    "CIRCLE_ATTACHMENT":32*MIB,
    "LEGACY_R2_AUDIT":32*MIB,
}
ENGINE_LIMIT=32*MIB

# Render preserves a service's internal DNS/name on rename. The converted
# private scanner is recognized only by its immutable service ID AND one of
# its two observed names. Other staging services are never eligible.
IDENTITIES = {
    "producer": ("srv-d6346v1r0fns73ec6ll0", frozenset({"verifyd-backend"})),
    "scanner": ("srv-dcjhdh2fngtc73drfca0", frozenset({
        "verifyd-upload-scanner-production", "verifyd-upload-scanner-staging"})),
}

def _key(name):
    key=os.getenv(name,"")
    if not re.fullmatch(r"[0-9a-fA-F]{64}",key):
        raise Rejected("invalid production signing configuration")
    return bytes.fromhex(key)

@lru_cache(maxsize=1)
def _video_producer_store(pid, account, access, secret):
    # Cache only restricted producer connections in this process. No jobs,
    # signing keys, payloads or verdicts are shared across inspections.
    from video_put import configure_video_put
    store = R2ProductionStore(account, access, secret)
    configure_video_put(store.client, account, store.bucket, quarantine=True, request_manifest=True)
    store._video_producer = True
    return store


def _mailbox(role, *, reuse_store=False):
    if role not in IDENTITIES or os.getenv("VERIFYD_PRODUCTION_MAILBOX_ENABLED")!="1":
        raise Rejected("production mailbox not explicitly configured")
    expected_id, names = IDENTITIES[role]
    if (os.getenv("RENDER_SERVICE_ID") != expected_id
            or os.getenv("RENDER_SERVICE_NAME") not in names):
        raise Rejected("production service identity mismatch")
    if any(k.startswith("VERIFYD_VALIDATION_") and v for k,v in os.environ.items()):
        raise Rejected("validation credential configured in production")
    other="scanner" if role=="producer" else "producer"
    if any(os.getenv("VERIFYD_PRODUCTION_"+other.upper()+"_"+name)
           for name in ("ACCESS_KEY","SECRET_KEY")):
        raise Rejected("other role credential configured")
    prefix="VERIFYD_PRODUCTION_"+role.upper()
    request_key=_key("VERIFYD_PRODUCTION_MAILBOX_REQUEST_KEY_HEX")
    result_key=_key("VERIFYD_PRODUCTION_MAILBOX_RESULT_KEY_HEX")
    if request_key==result_key:
        raise Rejected("separate mailbox keys required")
    credentials=(os.getenv("VERIFYD_PRODUCTION_R2_ACCOUNT_ID",""),
                 os.getenv(prefix+"_ACCESS_KEY",""),
                 os.getenv(prefix+"_SECRET_KEY",""))
    if reuse_store and role=="producer":
        store=_video_producer_store(os.getpid(), *credentials)
    else:
        store=R2ProductionStore(*credentials)
    return Mailbox(store,request_key,result_key)

def scan_for_flow(flow,payload,*,mailbox_factory=_mailbox,transport=_scan_fixed_payload):
    limit=ELIGIBLE_LIMITS.get(flow)
    if (not limit or type(payload) is not bytes or not 0<len(payload)<=limit):
        raise Rejected("flow excluded from bounded production candidate")
    return transport(payload,mailbox_factory=mailbox_factory,on_completed=_cleanup_completed)

def _cleanup_completed(mailbox, job):
    if type(mailbox.store) is not R2ProductionStore:
        raise Rejected("production cleanup requires fixed production store")
    mailbox.store.cleanup_completed_job(job.job_id)

def production_poller(scan):
    mailbox=_mailbox("scanner")
    if type(mailbox.store) is not R2ProductionStore:
        raise Rejected("dedicated production storage required")
    return _fixed_r2_poller(mailbox,scan,scanner_limit=ENGINE_LIMIT)
