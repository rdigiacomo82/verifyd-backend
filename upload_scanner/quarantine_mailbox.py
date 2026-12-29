"""Fixed-bucket outbound R2 mailbox protocol. Not itself an admission hook.

No URLs, filenames, account IDs, provider IDs, or storage paths from users are
accepted. Caller must durably bind a returned Job to an authorized owner/action.
The scanner role must have only its dedicated environment bucket credentials and no app DB.
A verified result does NOT publish anything or assert that a file is safe.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, asdict
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import stat
import tempfile
import threading
import time

BUCKET = "verifyd-upload-quarantine-validation"
PRODUCTION_BUCKET = "verifyd-upload-quarantine-production"
PREFIX = "mailbox-v1/"
CHUNK = 1024 * 1024
MAX_TRANSPORT_BYTES = 2048 * CHUNK  # transport only, NOT scanner support
MAX_CONTROL_BYTES = 4096
TTL = 3600
_HEX32 = re.compile(r"[0-9a-f]{32}\Z")
_HEX64 = re.compile(r"[0-9a-f]{64}\Z")

class Rejected(Exception):
    """No publication permitted."""
class Pending(Rejected):
    """No verified verdict exists yet."""

def mac(key, domain, body):
    if not isinstance(key, bytes) or len(key) < 32:
        raise Rejected("invalid mailbox key")
    return hmac.new(key, domain + b"\0" + body, hashlib.sha256).hexdigest()

def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")

def signed(value, key, domain):
    body = canonical(value)
    return canonical({"body": value, "mac": mac(key, domain, body)})

def opened(blob, key, domain):
    if not isinstance(blob, bytes) or len(blob) > MAX_CONTROL_BYTES:
        raise Rejected("invalid control object")
    try:
        envelope = json.loads(blob)
        if type(envelope) is not dict or (set(envelope) != {"body", "mac"} and not (domain == b"result-v1" and set(envelope) == {"body", "mac", "proof"} and isinstance(envelope["proof"], str) and len(envelope["proof"]) == 128)):
            raise ValueError()
        actual = envelope["mac"]
        body = envelope["body"]
        if (type(body) is not dict or type(actual) is not str
                or not hmac.compare_digest(actual, mac(key, domain, canonical(body)))):
            raise ValueError()
        return body
    except (ValueError, TypeError, UnicodeError, RecursionError, KeyError):
        raise Rejected("invalid control object") from None

@dataclass(frozen=True)
class Job:
    job_id: str
    size: int
    sha256: str
    created: int
    expires: int

    def validate(self, now):
        if (type(self.job_id) is not str or not _HEX32.fullmatch(self.job_id)
                or type(self.sha256) is not str or not _HEX64.fullmatch(self.sha256)
                or type(self.size) is not int or not 0 < self.size <= MAX_TRANSPORT_BYTES
                or type(self.created) is not int or type(self.expires) is not int
                or self.expires != self.created + TTL
                or not self.created - 30 <= now < self.expires):
            raise Rejected("invalid or expired job")

def object_key(job_id, kind):
    if type(job_id) is not str or not _HEX32.fullmatch(job_id) or kind not in {"payload", "request", "result"}:
        raise Rejected("invalid object address")
    return f"{PREFIX}{kind}/{job_id}"

@contextmanager
def private_source(path):
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(fd, "rb") as source:
        info = os.fstat(source.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                or info.st_mode & 0o077 or info.st_nlink != 1):
            raise Rejected("not an exclusive private regular file")
        yield source, info.st_size

def copy_checked(source, target, size):
    if type(size) is not int or not 0 < size <= MAX_TRANSPORT_BYTES:
        raise Rejected("invalid input length")
    count = 0
    digest = hashlib.sha256()
    while True:
        block = source.read(min(CHUNK, size - count + 1))
        if not block:
            break
        if type(block) is not bytes:
            raise Rejected("invalid stream")
        count += len(block)
        if count > size:
            raise Rejected("length mismatch")
        digest.update(block)
        target.write(block)
    if count != size:
        raise Rejected("length mismatch")
    return digest.hexdigest()


def _snapshot(source, target, size, *, video=False):
    """One private scratch buffer per bounded video producer submission.

    Only fall back before starting I/O. A partial or failed copy must never
    be resubmitted, signed or offered to the scanner.
    """
    if (not video or type(size) is not int or not 8*CHUNK <= size <= 32*CHUNK
            or os.getenv("VERIFYD_VIDEO_SCAN_BUFFER", "1") != "1"
            or not callable(getattr(source, "readinto", None))):
        return copy_checked(source, target, size)
    try:
        buf = memoryview(bytearray(CHUNK // 2))
    except MemoryError:
        return copy_checked(source, target, size)
    left = size
    digest = hashlib.sha256()
    while left:
        block = buf[:left]
        n = source.readinto(block)
        if type(n) is not int or not 0 < n <= len(block):
            raise Rejected("length mismatch")
        digest.update(block[:n])
        if target.write(block[:n]) != n:
            raise Rejected("incomplete snapshot")
        left -= n
    if source.read(1) != b"":
        raise Rejected("length mismatch")
    return digest.hexdigest()


class Mailbox:
    """Store implementation: create_once(key, stream, count), open(key).

    open is a context manager yielding (stream, length); absent raises
    FileNotFoundError. No release or storage promotion operation is exposed.
    """
    def __init__(self, store, request_key, result_key, clock=time.time):
        if (not isinstance(request_key, bytes) or not isinstance(result_key, bytes)
                or len(request_key) < 32 or len(result_key) < 32
                or hmac.compare_digest(request_key, result_key)):
            raise Rejected("separate mailbox keys required")
        self.store, self.request_key, self.result_key, self.clock = store, request_key, result_key, clock

    def _write_control(self, key, value, secret, domain, *, delegated=False):
        import io
        blob = signed(value, secret, domain)
        if delegated:
            if domain != b"result-v1": raise Rejected("unexpected delegated proof")
            from upload_scanner.quarantine_delegation import sign_result
            envelope = json.loads(blob)
            envelope["proof"] = sign_result(secret, value)
            blob = canonical(envelope)
        if len(blob) > MAX_CONTROL_BYTES:
            raise Rejected("control too large")
        self.store.create_once(key, io.BytesIO(blob), len(blob))

    def _read_control(self, key, secret, domain):
        with self.store.open(key) as (body, length):
            if type(length) is not int or not 0 < length <= MAX_CONTROL_BYTES:
                raise Rejected("invalid control length")
            blob = body.read(MAX_CONTROL_BYTES + 1)
            if len(blob) != length:
                raise Rejected("control length mismatch")
        return opened(blob, secret, domain)

    def submit(self, file_path, *, authorized_limit, delegated=False):
        """Snapshot after existing authorization and entitlement checks.
        Return job for owner-bound DB persistence. Orphans expire via lifecycle.
        """
        if type(delegated) is not bool or type(authorized_limit) is not int or not 0 < authorized_limit <= MAX_TRANSPORT_BYTES:
            raise Rejected("invalid authorized limit")
        with private_source(file_path) as (src, size), tempfile.TemporaryFile() as snapshot:
            if not 0 < size <= authorized_limit:
                raise Rejected("existing upload limit exceeded")
            digest = _snapshot(src, snapshot, size,
                               video=not delegated and getattr(self.store, "_video_producer", False) is True)
            snapshot.seek(0)
            now = int(self.clock())
            job = Job(secrets.token_hex(16), size, digest, now, now + TTL)
            job.validate(now)
            self.store.create_once(object_key(job.job_id, "payload"), snapshot, size)
            # Manifest is published only after the full payload is committed.
            manifest = asdict(job)
            if delegated: manifest["delegated"] = True
            self._write_control(object_key(job.job_id, "request"), manifest, self.request_key, b"request-v1")
            return job

    def scan_one(self, job_id, scan, *, scanner_limit):
        """Execute only an authenticated manifest; download into private scratch.
        Scanner-limit failures never become clean verdicts. No untrusted URLs.
        """
        try:
            raw = self._read_control(object_key(job_id, "request"), self.request_key, b"request-v1")
            delegated = raw.pop("delegated", False)
            if type(delegated) is not bool: raise Rejected("invalid delegated marker")
            job = Job(**raw)
            job.validate(int(self.clock()))
            if job.job_id != job_id:
                raise Rejected("job mismatch")
        except (FileNotFoundError, TypeError):
            raise Rejected("unavailable request") from None
        status = "inconclusive"
        if type(scanner_limit) is int and 0 < job.size <= scanner_limit <= MAX_TRANSPORT_BYTES:
            with tempfile.TemporaryDirectory(prefix="verifyd-mailbox-") as directory:
                path = Path(directory) / "sample"
                try:
                    with self.store.open(object_key(job_id, "payload")) as (source, length):
                        if length != job.size:
                            raise Rejected("payload mismatch")
                        with path.open("xb") as target:
                            digest = copy_checked(source, target, job.size)
                    if not hmac.compare_digest(digest, job.sha256):
                        raise Rejected("payload mismatch")
                    verdict = scan(path)
                    if verdict in ("no_detection", "blocked"):
                        status = verdict
                except Exception:
                    # No errors, paths, payloads, or credentials in logs.
                    status = "inconclusive"
        now = int(self.clock())
        job.validate(now)
        result = {**asdict(job), "status": status, "scanned": now}
        self._write_control(object_key(job_id, "result"), result, self.result_key, b"result-v1", delegated=delegated)
        return status

    def verdict(self, job):
        """Job MUST come from caller's authenticated, owner-bound durable record."""
        now = int(self.clock())
        job.validate(now)
        try:
            result = self._read_control(object_key(job.job_id, "result"), self.result_key, b"result-v1")
        except FileNotFoundError:
            raise Pending("awaiting inspection") from None
        if (set(result) != set(asdict(job)) | {"status", "scanned"}
                or any(type(result[k]) is not type(v) or result[k] != v for k,v in asdict(job).items())
                or type(result["scanned"]) is not int
                or not job.created - 30 <= result["scanned"] <= min(now + 30, job.expires - 1)
                or result["status"] not in ("no_detection", "blocked", "inconclusive")):
            raise Rejected("mismatched result")
        return result["status"]

    @contextmanager
    def verified_snapshot(self, job):
        """Return exact inspected bytes in a private snapshot, never a signed URL.
        Recheck owner/membership and intended action in caller before consuming.
        """
        if self.verdict(job) != "no_detection":
            raise Rejected("not accepted by scanner")
        with self.store.open(object_key(job.job_id, "payload")) as (source, length):
            if length != job.size:
                raise Rejected("payload mismatch")
            with tempfile.TemporaryFile() as target:
                digest = copy_checked(source, target, job.size)
                if not hmac.compare_digest(digest, job.sha256):
                    raise Rejected("payload mismatch")
                job.validate(int(self.clock()))
                target.seek(0)
                yield target

class _R2FixedStore:
    """Fixed bucket selected by a concrete deployment-only role class."""
    bucket = None
    def __init__(self, account_id, access_key, secret_key):
        if (not isinstance(account_id, str) or not _HEX32.fullmatch(account_id)
                or not access_key or not secret_key
                or self.bucket not in (BUCKET, PRODUCTION_BUCKET)):
            raise Rejected("invalid fixed storage configuration")
        import boto3
        from botocore.config import Config
        self.client = boto3.session.Session().client("s3",
            endpoint_url=f"https://{account_id}.r2.cloudflarestorage.com",
            region_name="auto", aws_access_key_id=access_key,
            aws_secret_access_key=secret_key, verify=True,
            config=Config(signature_version="s3v4", proxies={}, connect_timeout=5,
                          read_timeout=60, retries={"total_max_attempts": 2},
                          request_checksum_calculation="when_required",
                          response_checksum_validation="when_required",
                          s3={"addressing_style":"path"}))
    @staticmethod
    def _key(key):
        if not re.fullmatch(r"mailbox-v1/(payload|request|result)/[0-9a-f]{32}", key):
            raise Rejected("invalid storage address")
        return key
    def create_once(self, key, stream, count):
        self.client.put_object(Bucket=self.bucket, Key=self._key(key), Body=stream,
                               ContentLength=count, ContentType="application/octet-stream",
                               IfNoneMatch="*")
    @contextmanager
    def open(self, key):
        from botocore.exceptions import ClientError
        try:
            obj = self.client.get_object(Bucket=self.bucket, Key=self._key(key))
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") in ("NoSuchKey", "404", "NotFound"):
                raise FileNotFoundError() from None
            raise
        try:
            yield obj["Body"], obj["ContentLength"]
        finally:
            obj["Body"].close()

class R2ValidationStore(_R2FixedStore):
    """Only the synthetic validation bucket."""
    bucket = BUCKET

class R2ProductionStore(_R2FixedStore):
    """Only the dedicated production quarantine; not shared app storage."""
    bucket = PRODUCTION_BUCKET

    def __init__(self, account_id, access_key, secret_key):
        super().__init__(account_id, access_key, secret_key)
        # Cleanup must not inherit the long scan-transfer read deadline. This
        # separate client uses the same restricted credentials, fixed bucket,
        # certificate verification, and no environment proxies.
        import boto3
        from botocore.config import Config
        self._cleanup_client = boto3.session.Session().client("s3",
            endpoint_url=f"https://{account_id}.r2.cloudflarestorage.com",
            region_name="auto", aws_access_key_id=access_key,
            aws_secret_access_key=secret_key, verify=True,
            config=Config(signature_version="s3v4", proxies={}, connect_timeout=2,
                          read_timeout=3, retries={"total_max_attempts":1},
                          s3={"addressing_style":"path"},
                          request_checksum_calculation="when_required",
                          response_checksum_validation="when_required"))

    def cleanup_completed_job(self, job_id):
        # Never accept an arbitrary storage key. Delete the request first so
        # the poller cannot discover a fresh request after its verdict is
        # removed. Only the three copies for this authenticated job qualify.
        request, payload, result = (object_key(job_id, kind)
                                    for kind in ("request", "payload", "result"))

        def delete(key):
            self._cleanup_client.delete_object(Bucket=PRODUCTION_BUCKET, Key=key)

        delete(request)  # The SDK raises on failure. No other delete may start first.
        worker = None
        payload_error = None
        if (getattr(self, "_video_producer", False) is True
                and os.getenv("VERIFYD_VIDEO_CLEANUP_PARALLEL", "1") == "1"):
            # Reuse the same short-timeout client. Collect failures here so
            # the helper never prints an SDK traceback or a private key.
            def delete_payload():
                nonlocal payload_error
                try:
                    delete(payload)
                except Exception as exc:
                    payload_error = exc

            try:
                worker = threading.Thread(target=delete_payload, name="video-payload-cleanup")
                worker.start()
            except (OSError, RuntimeError, MemoryError):
                # Fall back only before dispatch. An already started thread
                # retains its ident even if it has finished.
                if worker is None or worker.ident is None:
                    worker = None
        if worker is None:
            delete(payload)
            delete(result)
            return
        try:
            delete(result)
        finally:
            worker.join()
        if payload_error is not None:
            raise payload_error
