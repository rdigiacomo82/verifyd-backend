import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from contextlib import contextmanager
from dataclasses import replace
from upload_scanner.quarantine_mailbox import (
    Mailbox, Job, Rejected, Pending, object_key, signed, CHUNK,
    TTL, MAX_TRANSPORT_BYTES, MAX_CONTROL_BYTES
)

class DiskStore:
    """Test-only private disk stand-in for object storage. No network or credentials."""
    def __init__(self, directory):
        self.root = Path(directory)
    def path(self, key):
        return self.root / key
    def create_once(self, key, stream, count):
        path = self.path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        total = 0
        with path.open("xb") as out:
            while True:
                data = stream.read(CHUNK)
                if not data:
                    break
                total += len(data)
                out.write(data)
        if total != count:
            raise AssertionError("wrong stored size")
    @contextmanager
    def open(self, key):
        path = self.path(key)
        with path.open("rb") as file:
            yield file, path.stat().st_size

class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = DiskStore(self.temp.name)
        self.now = 1800000000
        self.request = b"r"*32
        self.result = b"s"*32
        self.mail = Mailbox(self.store, self.request, self.result, lambda:self.now)
        self.path = Path(self.temp.name)/"input"
        self.path.write_bytes(b"harmless synthetic input")
        self.path.chmod(0o600)
    def submit(self):
        return self.mail.submit(self.path, authorized_limit=self.path.stat().st_size)
    def scan(self, job, result="no_detection", limit=32*CHUNK):
        return self.mail.scan_one(job.job_id, lambda _:result, scanner_limit=limit)
    def test_pending_then_exact_result(self):
        job = self.submit()
        with self.assertRaises(Pending): self.mail.verdict(job)
        self.assertEqual(self.scan(job), "no_detection")
        with self.mail.verified_snapshot(job) as stream:
            self.assertEqual(stream.read(), self.path.read_bytes())
    def test_tampered_payload_before_scan(self):
        job = self.submit()
        self.store.path(object_key(job.job_id,"payload")).write_bytes(b"x"*job.size)
        self.assertEqual(self.scan(job), "inconclusive")
        with self.assertRaises(Rejected):
            with self.mail.verified_snapshot(job): pass
    def test_tampered_after_scan_never_released(self):
        job = self.submit()
        self.scan(job)
        self.store.path(object_key(job.job_id,"payload")).write_bytes(b"x"*job.size)
        with self.assertRaises(Rejected):
            with self.mail.verified_snapshot(job): pass
    def test_bad_result_mac_never_released(self):
        job = self.submit()
        self.scan(job)
        path = self.store.path(object_key(job.job_id,"result"))
        path.write_bytes(path.read_bytes().replace(b"no_detection", b"blocked"))
        with self.assertRaises(Rejected): self.mail.verdict(job)
    def test_wrong_job_and_replay(self):
        first, second = self.submit(), self.submit()
        self.scan(first)
        self.store.path(object_key(second.job_id,"result")).write_bytes(
            self.store.path(object_key(first.job_id,"result")).read_bytes())
        with self.assertRaises(Rejected): self.mail.verdict(second)
        with self.assertRaises(Rejected): self.mail.verdict(replace(first, size=first.size+1))
    def test_expired(self):
        job = self.submit()
        self.scan(job)
        self.now += TTL
        with self.assertRaises(Rejected): self.mail.verdict(job)
        with self.assertRaises(Rejected): self.scan(job)
    def test_no_detection_only(self):
        for verdict in ("blocked","unknown",None):
            job = self.submit()
            self.scan(job, verdict)
            with self.assertRaises(Rejected):
                with self.mail.verified_snapshot(job): pass
    def test_scanner_limit_fail_closed(self):
        job = self.submit()
        called = []
        self.assertEqual(self.mail.scan_one(job.job_id, lambda p:called.append(p), scanner_limit=1), "inconclusive")
        self.assertEqual(called, [])
    def test_request_not_authenticated(self):
        job = self.submit()
        request = self.store.path(object_key(job.job_id,"request"))
        request.write_bytes(request.read_bytes().replace(job.sha256.encode(), b"0"*64))
        called=[]
        with self.assertRaises(Rejected):
            self.mail.scan_one(job.job_id, lambda p:called.append(p), scanner_limit=100)
        self.assertEqual(called,[])
    def test_bounded_manifest(self):
        job = self.submit()
        self.store.path(object_key(job.job_id,"request")).write_bytes(b"x"*(MAX_CONTROL_BYTES+1))
        with self.assertRaises(Rejected): self.scan(job)
    def test_existing_entitlement_and_private_file(self):
        with self.assertRaises(Rejected): self.mail.submit(self.path, authorized_limit=1)
        self.path.chmod(0o644)
        with self.assertRaises(Rejected): self.submit()
        self.path.chmod(0o600)
        symlink = self.path.with_name("link"); symlink.symlink_to(self.path)
        with self.assertRaises(OSError): self.mail.submit(symlink, authorized_limit=100)
    def test_create_once(self):
        job=self.submit()
        self.scan(job)
        with self.assertRaises(FileExistsError): self.scan(job, "blocked")
        self.assertEqual(self.mail.verdict(job),"no_detection")
    def test_distinct_keys_and_invalid_ids(self):
        with self.assertRaises(Rejected): Mailbox(self.store,self.request,self.request)
        with self.assertRaises(Rejected): object_key("../escape","payload")
        with self.assertRaises(Rejected): object_key("f"*32,"../../escape")
    def test_transport_above_old_limit(self):
        # Real 33 MiB transfer in bounded-sized chunks; not an AV engine test.
        self._large_transport(33)
    @unittest.skipUnless(os.getenv("VERIFYD_TEST_LARGE_MAILBOX") == "1", "opt-in local 500 MiB test")
    def test_transport_500_mib(self):
        self._large_transport(500)
    def _large_transport(self, mib):
        with self.path.open("wb") as f:
            f.write(b"synthetic transport fixture\n")
            f.truncate(mib * CHUNK)
        job=self.submit()
        self.assertEqual(job.size,mib*CHUNK)
        digest=hashlib.sha256()
        with self.path.open("rb") as f:
            while chunk:=f.read(CHUNK): digest.update(chunk)
        self.assertEqual(job.sha256,digest.hexdigest())
        self.assertEqual(self.scan(job,limit=mib*CHUNK),"no_detection")
        with self.mail.verified_snapshot(job) as f:
            self.assertEqual(f.read(len(b"synthetic transport fixture")),b"synthetic transport fixture")
            f.seek(0,2); self.assertEqual(f.tell(),mib*CHUNK)
        # This tests the transport only; scan() callback above is a mock verdict.
        self.assertLessEqual(job.size,MAX_TRANSPORT_BYTES)

if __name__ == "__main__":
    unittest.main()
