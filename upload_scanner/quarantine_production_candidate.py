"""Dormant production mailbox transport candidate for bounded existing lanes.

No service creation, live flags, secrets, migration or application release.
Only five existing byte-upload routes have reviewed maxima below the engine
cap. Larger or asynchronous routes MUST remain disabled until separately
implemented and capacity-tested. Never set production flags on a staging
service or before credential, engine and latency validation.
"""
import os
import re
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
}
ENGINE_LIMIT=32*MIB

def _key(name):
    key=os.getenv(name,"")
    if not re.fullmatch(r"[0-9a-fA-F]{64}",key):
        raise Rejected("invalid production signing configuration")
    return bytes.fromhex(key)

def _mailbox(role):
    identities={"producer":"verifyd-backend","scanner":"verifyd-upload-scanner-production"}
    if (role not in identities
            or os.getenv("VERIFYD_PRODUCTION_MAILBOX_ENABLED")!="1"
            or os.getenv("RENDER_SERVICE_NAME")!=identities[role]):
        raise Rejected("production mailbox not explicitly configured")
    other="scanner" if role=="producer" else "producer"
    if any(os.getenv("VERIFYD_PRODUCTION_"+other.upper()+"_"+name)
           for name in ("ACCESS_KEY","SECRET_KEY")):
        raise Rejected("other role credential configured")
    prefix="VERIFYD_PRODUCTION_"+role.upper()
    store=R2ProductionStore(os.getenv("VERIFYD_PRODUCTION_R2_ACCOUNT_ID",""),
                           os.getenv(prefix+"_ACCESS_KEY",""),
                           os.getenv(prefix+"_SECRET_KEY",""))
    return Mailbox(store,_key("VERIFYD_PRODUCTION_MAILBOX_REQUEST_KEY_HEX"),
                        _key("VERIFYD_PRODUCTION_MAILBOX_RESULT_KEY_HEX"))

def scan_for_flow(flow,payload,*,mailbox_factory=_mailbox,transport=_scan_fixed_payload):
    limit=ELIGIBLE_LIMITS.get(flow)
    if (not limit or type(payload) is not bytes or not 0<len(payload)<=limit):
        raise Rejected("flow excluded from bounded production candidate")
    return transport(payload,mailbox_factory=mailbox_factory)

def production_poller(scan):
    mailbox=_mailbox("scanner")
    if type(mailbox.store) is not R2ProductionStore:
        raise Rejected("dedicated production storage required")
    return _fixed_r2_poller(mailbox,scan,scanner_limit=ENGINE_LIMIT)
