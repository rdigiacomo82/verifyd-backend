import hashlib
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from upload_scanner.service import MAX_BYTES, create_app, scan_file


class ScannerResponseTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.token = "test-only-" + "x" * 32
        self.paths = []
        self.payloads = []
        def scanner(path):
            self.paths.append(path)
            self.payloads.append(path.read_bytes())
            return "no_detection"
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app(token=self.token, scanner=scanner)),
            base_url="http://scanner.invalid")
        self.headers = {"authorization": "Bearer " + self.token,
                        "content-type": "application/octet-stream"}

    async def asyncTearDown(self):
        await self.client.aclose()

    async def test_authorized_bounded_scan_returns_hash_and_cleans_temp(self):
        payload = b"synthetic benign test"
        r = await self.client.post("/v1/scan", content=payload, headers=self.headers)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["status"], "no_detection")
        self.assertEqual(r.json()["sha256"], hashlib.sha256(payload).hexdigest())
        self.assertEqual(self.payloads, [payload])
        self.assertFalse(self.paths[0].exists())
        self.assertFalse(self.paths[0].parent.exists())

    async def test_unauthorized_not_scanned(self):
        r = await self.client.post("/v1/scan", content=b"a",
                                   headers={"content-type": "application/octet-stream"})
        self.assertEqual(r.status_code, 401)
        self.assertEqual(self.payloads, [])

    async def test_oversize_not_scanned(self):
        headers = {**self.headers, "content-length": str(MAX_BYTES + 1)}
        r = await self.client.post("/v1/scan", content=b"a", headers=headers)
        self.assertEqual(r.status_code, 413)
        self.assertEqual(self.payloads, [])

    async def test_false_length_not_scanned(self):
        r = await self.client.post("/v1/scan", content=b"abc",
                                   headers={**self.headers, "content-length": "1"})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(self.payloads, [])
    
    async def test_wrong_content_type_not_scanned(self):
        r = await self.client.post("/v1/scan", content=b"abc",
                                   headers={**self.headers, "content-type": "text/html"})
        self.assertEqual(r.status_code, 415)
        self.assertEqual(self.payloads, [])

    async def test_distinct_requests_isolated(self):
        for payload in (b"first", b"second"):
            r = await self.client.post("/v1/scan", content=payload, headers=self.headers)
            self.assertEqual(r.status_code, 200)
        self.assertNotEqual(self.paths[0].parent, self.paths[1].parent)
        self.assertEqual(self.payloads, [b"first", b"second"])
        self.assertTrue(all(not p.exists() for p in self.paths))

    async def test_failed_scanner_not_clean(self):
        def failed(path):
            raise RuntimeError("internal test")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app(token=self.token, scanner=failed)),
            base_url="http://scanner.invalid") as client:
            r = await client.post("/v1/scan", content=b"abc", headers=self.headers)
            self.assertEqual(r.status_code, 503)
            self.assertEqual(r.json()["status"], "inconclusive")

    async def test_blocked_result_not_clean(self):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app(token=self.token, scanner=lambda _: "blocked")),
            base_url="http://scanner.invalid") as client:
            r = await client.post("/v1/scan", content=b"abc", headers=self.headers)
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()["status"], "blocked")

    async def test_short_missing_secret_fails_closed(self):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app(token="short")),
            base_url="http://scanner.invalid") as client:
            r = await client.post("/v1/scan", content=b"a", headers=self.headers)
            self.assertEqual(r.status_code, 503)


class ClamAVContractTests(unittest.TestCase):
    def test_exit_code_mapping_and_flags(self):
        with tempfile.TemporaryDirectory() as d:
            sample = Path(d) / "sample"
            sample.write_bytes(b"synthetic")
            for code, expected in [(0, "no_detection"), (1, "blocked"), (2, "inconclusive"), (-9, "inconclusive")]:
                with patch("upload_scanner.service.subprocess.run", return_value=subprocess.CompletedProcess([], code)) as run:
                    self.assertEqual(scan_file(sample), expected)
                    args, kwargs = run.call_args
                    self.assertIn("--alert-encrypted=yes", args[0])
                    self.assertIn("--fail-if-cvd-older-than=2", args[0])
                    self.assertIn("--alert-exceeds-max=yes", args[0])
                    self.assertEqual(kwargs["stdout"], subprocess.DEVNULL)
                    self.assertNotIn("UPLOAD_SCANNER_TOKEN", kwargs["env"])

    def test_missing_or_timed_out_engine_not_clean(self):
        for error in (FileNotFoundError(), subprocess.TimeoutExpired("clamscan", 1)):
            with patch("upload_scanner.service.subprocess.run", side_effect=error):
                self.assertEqual(scan_file(Path("/tmp/sample")), "inconclusive")
