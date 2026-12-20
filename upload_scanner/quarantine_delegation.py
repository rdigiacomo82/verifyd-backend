"""Read-only, single-job delegated quarantine access; no permanent worker key.

The producer derives Cloudflare R2 session credentials locally from its existing
quarantine-only parent. Queue descriptors stay in private Redis, not RQ args.
Workers only get temporary access to the two exact files and public signature
verification keys. No consumer, scanner, or producer permanent key is copied.
This code is opt-in; existing synchronous mailbox jobs keep their old format.
"""
from __future__ import annotations
import base64
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import hmac
import json
import os
import re
import time
from upload_scanner.quarantine_mailbox import (
    Job, PRODUCTION_BUCKET, MAX_CONTROL_BYTES, Pending, Rejected, canonical,
    object_key, copy_checked,
)

REQUEST_DOMAIN = b"verifyd-delegated-request-ed25519-v1"
RESULT_DOMAIN = b"verifyd-delegated-result-ed25519-v1"
HEX32 = re.compile(r"[0-9a-f]{32}\Z")
HEX64 = re.compile(r"[0-9a-f]{64}\Z")
ACTIONS = ("GetObject", "HeadObject")
MAX_DESCRIPTOR = 8192

def _private(master, domain):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    if type(master) is not bytes or len(master) != 32:
        raise Rejected("invalid delegation signing configuration")
    seed = hmac.digest(master, domain, "sha256")
    return Ed25519PrivateKey.from_private_bytes(seed)

def public_key(master, domain):
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
    return _private(master, domain).public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex()

def _sign(master, domain, body):
    return _private(master, domain).sign(domain + b"\0" + canonical(body)).hex()

def _verify(public, domain, body, signature):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    try:
        if not isinstance(public,str) or not HEX64.fullmatch(public):
            raise ValueError()
        if not isinstance(signature,str) or not re.fullmatch(r"[0-9a-f]{128}",signature):
            raise ValueError()
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(public)).verify(
            bytes.fromhex(signature), domain + b"\0" + canonical(body))
    except Exception:
        raise Rejected("invalid delegation signature") from None

def sign_result(result_key, body):
    return _sign(result_key, RESULT_DOMAIN, body)

def sign_handoff(request_key, body):
    return canonical({"body":body,"signature":_sign(request_key,REQUEST_DOMAIN,body)})

def open_handoff(blob, public):
    try:
        if type(blob) is not bytes or not 0 < len(blob) <= MAX_DESCRIPTOR:
            raise ValueError()
        envelope=json.loads(blob)
        if type(envelope) is not dict or set(envelope)!={"body","signature"} or type(envelope["body"]) is not dict:
            raise ValueError()
        _verify(public, REQUEST_DOMAIN, envelope["body"], envelope["signature"])
        return envelope["body"]
    except Exception:
        raise Rejected("invalid delegated handoff") from None

def b64url(data):
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")

def unb64url(value):
    return base64.b64decode(value+"="*(-len(value)%4),altchars=b"-_",validate=True)

def _claims(job, account, access, now):
    job.validate(now)
    if not HEX32.fullmatch(account) or not HEX32.fullmatch(access):
        raise Rejected("invalid delegation identity")
    return {"bucket":PRODUCTION_BUCKET,"actions":list(ACTIONS),
            "paths":{"prefixPaths":[],"objectPaths":[object_key(job.job_id,"payload"),object_key(job.job_id,"result")]},
            "sub":account,"iss":access,"aud":account+".r2.cloudflarestorage.com",
            "iat":now,"exp":job.expires}

def mint(job, *, clock=time.time):
    """Only the established production API identity may mint. No network API."""
    from upload_scanner.quarantine_production_candidate import IDENTITIES
    ident, names = IDENTITIES["producer"]
    if (os.getenv("VERIFYD_PRODUCTION_MAILBOX_ENABLED")!="1"
         or os.getenv("RENDER_SERVICE_ID")!=ident or os.getenv("RENDER_SERVICE_NAME") not in names):
        raise Rejected("production producer required")
    account=os.getenv("VERIFYD_PRODUCTION_R2_ACCOUNT_ID","")
    access=os.getenv("VERIFYD_PRODUCTION_PRODUCER_ACCESS_KEY","")
    secret=os.getenv("VERIFYD_PRODUCTION_PRODUCER_SECRET_KEY","")
    if not HEX64.fullmatch(secret):
        raise Rejected("invalid delegated parent")
    claims=_claims(job,account,access,int(clock()))
    prefix=b64url(canonical({"alg":"HS256","typ":"JWT"}))+"."+b64url(canonical(claims))
    jwt=prefix+"."+b64url(hmac.digest(secret.encode("ascii"),prefix.encode("ascii"),"sha256"))
    # The derived secret is reconstructed only inside the authorized reader.
    return {"account":account,"access":access,"session":base64.b64encode(("jwt/"+jwt).encode("ascii")).decode("ascii")}

def validate_credential(job, credential, *, now):
    """Require exact object scope, actions, audience and job expiry in signed handoff."""
    try:
        if type(credential) is not dict or set(credential)!={"account","access","session"}:
            raise ValueError()
        account,access,session=(credential[x] for x in ("account","access","session"))
        if not isinstance(session,str) or len(session)>4096: raise ValueError()
        token=base64.b64decode(session,validate=True).decode("ascii")
        if not token.startswith("jwt/"): raise ValueError()
        jwt=token[4:]
        a,b,c=jwt.split(".")
        if json.loads(unb64url(a))!={"alg":"HS256","typ":"JWT"} or len(unb64url(c))!=32: raise ValueError()
        claims=json.loads(unb64url(b))
        issued=claims["iat"]
        if type(issued) is not int or not job.created-30<=issued<=now+30 or now>=job.expires:
            raise ValueError()
        if claims!=_claims(job,account,access,issued): raise ValueError()
        return account,access,session,hashlib.sha256(jwt.encode("ascii")).hexdigest()
    except Exception:
        raise Rejected("invalid scoped session capability") from None

class ScopedReadStore:
    """Fixed bucket, exact job payload/result only. No create/list/delete method."""
    def __init__(self, job, credential, *, clock=time.time):
        account,access,session,secret=validate_credential(job,credential,now=int(clock()))
        import boto3
        from botocore.config import Config
        self.client=boto3.session.Session().client("s3",
            endpoint_url="https://"+account+".r2.cloudflarestorage.com",region_name="auto",
            aws_access_key_id=access,aws_secret_access_key=secret,aws_session_token=session,
            verify=True,config=Config(signature_version="s3v4", proxies={},connect_timeout=5,
                read_timeout=60,retries={"total_max_attempts":2},s3={"addressing_style":"path"},
                request_checksum_calculation="when_required",response_checksum_validation="when_required"))
        self.job=job
        self.clock=clock
    @contextmanager
    def open(self,key):
        self.job.validate(int(self.clock()))
        if key not in (object_key(self.job.job_id,"payload"),object_key(self.job.job_id,"result")):
            raise Rejected("unrelated object denied")
        from botocore.exceptions import ClientError
        try:
            obj=self.client.get_object(Bucket=PRODUCTION_BUCKET,Key=key)
        except ClientError as exc:
            status=exc.response.get("ResponseMetadata",{}).get("HTTPStatusCode")
            if status==404: raise FileNotFoundError() from None
            raise Rejected("delegated access failed") from None
        try: yield obj["Body"],obj["ContentLength"]
        finally: obj["Body"].close()

class PublicVerifier:
    """Public verification only. Neither HMAC key nor a write credential is present."""
    def __init__(self, store, public, clock=time.time):
        self.store,self.public,self.clock=store,public,clock
    def verdict(self,job):
        now=int(self.clock())
        job.validate(now)
        try:
            with self.store.open(object_key(job.job_id,"result")) as (source,length):
                if type(length) is not int or not 0<length<=MAX_CONTROL_BYTES: raise Rejected("invalid result length")
                blob=source.read(MAX_CONTROL_BYTES+1)
                if len(blob)!=length: raise Rejected("invalid result length")
        except FileNotFoundError:
            raise Pending("awaiting inspection") from None
        try:
            envelope=json.loads(blob)
            if type(envelope) is not dict or set(envelope)!={"body","mac","proof"}: raise ValueError()
            result=envelope["body"]
            _verify(self.public,RESULT_DOMAIN,result,envelope["proof"])
            if (set(result)!=set(asdict(job))|{"status","scanned"}
                or any(type(result[k]) is not type(v) or result[k]!=v for k,v in asdict(job).items())
                or type(result["scanned"]) is not int
                or not job.created-30<=result["scanned"]<=min(now+30,job.expires-1)
                or result["status"] not in ("no_detection","blocked","inconclusive")): raise ValueError()
            return result["status"]
        except Exception:
            raise Rejected("invalid delegated result") from None
    @contextmanager
    def verified_snapshot(self,job):
        import tempfile
        if self.verdict(job)!="no_detection": raise Rejected("upload not accepted")
        with self.store.open(object_key(job.job_id,"payload")) as (source,length), tempfile.TemporaryFile() as target:
            if length!=job.size or not hmac.compare_digest(copy_checked(source,target,job.size),job.sha256):
                raise Rejected("delegated payload mismatch")
            job.validate(int(self.clock()))
            target.seek(0)
            yield target
