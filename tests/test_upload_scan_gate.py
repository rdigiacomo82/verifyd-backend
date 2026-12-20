"""Synthetic gate tests: no user data, app credentials, network or production DB."""
import ast
import asyncio
import hashlib
import os
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest
from unittest.mock import AsyncMock, patch

import httpx
from fastapi import HTTPException
import upload_scan_gate as gate

PAYLOAD = b"synthetic upload test only"
FLOW = "CIRCLE_ATTACHMENT"
FLAG = "VERIFYD_UPLOAD_SCAN_" + FLOW
ROOT = Path(__file__).resolve().parents[1]


def verdict(payload=PAYLOAD, status="no_detection"):
    return {"status": status, "byte_size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}


class ScanGateTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.environment = patch.dict(os.environ, {}, clear=True)
        self.environment.start()
        self.addCleanup(self.environment.stop)

    async def test_all_flows_disabled_by_default_and_no_io(self):
        with patch.object(gate, "_remote", new_callable=AsyncMock) as remote, patch.object(gate, "_read_private") as reader:
            for flow in gate.FLOWS:
                self.assertFalse(await gate.require_bytes_scan(flow, PAYLOAD))
                self.assertFalse(await gate.require_path_scan(flow, "/nonexistent", discard_on_error=True))
            remote.assert_not_called()
            reader.assert_not_called()

    async def test_each_flow_enables_independently(self):
        for flow in gate.FLOWS:
            with patch.dict(os.environ, {"VERIFYD_UPLOAD_SCAN_" + flow: "1"}):
                with patch.object(gate, "_remote", new_callable=AsyncMock, return_value=verdict()) as remote:
                    self.assertTrue(await gate.require_bytes_scan(flow, PAYLOAD))
                    remote.assert_awaited_once_with(PAYLOAD)
                    self.assertFalse(await gate.require_bytes_scan(next(f for f in gate.FLOWS if f != flow), PAYLOAD))

    async def test_invalid_flag_is_not_silent_bypass(self):
        os.environ[FLAG] = "typo"
        with self.assertRaises(HTTPException) as cm:
            await gate.require_bytes_scan(FLOW, PAYLOAD)
        self.assertEqual(cm.exception.status_code, 503)

    async def test_reject_detected_and_unverified_results(self):
        os.environ[FLAG] = "1"
        for result, status in [(verdict(status="blocked"), 422), (verdict(status="inconclusive"), 503),
                               (verdict(b"other data"), 503), ({**verdict(), "byte_size": True}, 503),
                               ({"status": "no_detection"}, 503), ([], 503), (None, 503)]:
            with self.subTest(result=result), patch.object(gate, "_remote", new_callable=AsyncMock, return_value=result):
                with self.assertRaises(HTTPException) as cm:
                    await gate.require_bytes_scan(FLOW, PAYLOAD)
                self.assertEqual(cm.exception.status_code, status)

    async def test_oversize_and_empty_never_sent(self):
        os.environ[FLAG] = "1"
        with patch.object(gate, "MAX_BYTES", 4), patch.object(gate, "_remote", new_callable=AsyncMock) as remote:
            for payload in (b"", b"12345"):
                with self.assertRaises(HTTPException) as cm:
                    await gate.require_bytes_scan(FLOW, payload)
                self.assertEqual(cm.exception.status_code, 413)
            remote.assert_not_called()

    async def test_no_unbounded_concurrent_requests(self):
        os.environ[FLAG] = "1"
        entered, release = asyncio.Event(), asyncio.Event()
        async def slow(payload):
            entered.set()
            await release.wait()
            return verdict(payload)
        with patch.object(gate, "_remote", side_effect=slow):
            first = asyncio.create_task(gate.require_bytes_scan(FLOW, PAYLOAD))
            await entered.wait()
            try:
                with self.assertRaises(HTTPException) as cm:
                    await gate.require_bytes_scan(FLOW, PAYLOAD)
                self.assertEqual(cm.exception.status_code, 503)
            finally:
                release.set()
                self.assertTrue(await first)
            self.assertTrue(await gate.require_bytes_scan(FLOW, PAYLOAD))

    async def test_timeout_and_transport_failure_fail_closed(self):
        os.environ[FLAG] = "1"
        for error in [httpx.ConnectError("synthetic connection failed"), TimeoutError(), ValueError("bad json")]:
            with patch.object(gate, "_remote", new_callable=AsyncMock, side_effect=error):
                with self.assertRaises(HTTPException) as cm:
                    await gate.require_bytes_scan(FLOW, PAYLOAD)
                self.assertEqual(cm.exception.status_code, 503)
                self.assertNotIn(str(error), str(cm.exception.detail)) if str(error) else None
        async def hangs(_):
            await asyncio.sleep(1)
        with patch.object(gate, "TOTAL_TIMEOUT_SECONDS", 0.01), patch.object(gate, "_remote", side_effect=hangs):
            with self.assertRaises(HTTPException) as cm:
                await gate.require_bytes_scan(FLOW, PAYLOAD)
            self.assertEqual(cm.exception.status_code, 503)

    async def test_private_file_scan_and_cleanup_on_rejection(self):
        os.environ[FLAG] = "1"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "opaque-sample"
            path.write_bytes(PAYLOAD); path.chmod(0o600)
            with patch.object(gate, "_remote", new_callable=AsyncMock, return_value=verdict()):
                self.assertTrue(await gate.require_path_scan(FLOW, path, discard_on_error=True))
                self.assertEqual(path.read_bytes(), PAYLOAD)
            with patch.object(gate, "_remote", new_callable=AsyncMock, return_value=verdict(status="blocked")):
                with self.assertRaises(HTTPException):
                    await gate.require_path_scan(FLOW, path, discard_on_error=True)
            self.assertFalse(path.exists())

    async def test_reject_changed_file_and_cleanup(self):
        os.environ[FLAG] = "1"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "opaque-sample"
            path.write_bytes(PAYLOAD); path.chmod(0o600)
            async def change(payload):
                path.write_bytes(b"changed after scan")
                return verdict(payload)
            with patch.object(gate, "_remote", side_effect=change):
                with self.assertRaises(HTTPException):
                    await gate.require_path_scan(FLOW, path, discard_on_error=True)
            self.assertFalse(path.exists())

    @unittest.skipUnless(hasattr(os, "O_NOFOLLOW"), "Linux production file semantics")
    async def test_refuse_symlink_hardlink_and_world_readable(self):
        os.environ[FLAG] = "1"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source"; path.write_bytes(PAYLOAD); path.chmod(0o644)
            link = Path(directory) / "link"; link.symlink_to(path)
            with patch.object(gate, "_remote", new_callable=AsyncMock) as remote:
                for candidate in (link, path):
                    with self.assertRaises(HTTPException):
                        await gate.require_path_scan(FLOW, candidate)
                path.chmod(0o600)
                hard = Path(directory) / "hard"; os.link(path, hard)
                with self.assertRaises(HTTPException):
                    await gate.require_path_scan(FLOW, hard)
                remote.assert_not_called()

    async def test_https_only_and_no_default_endpoint(self):
        os.environ[FLAG] = "1"
        os.environ["VERIFYD_UPLOAD_SCANNER_TOKEN"] = "x" * 48
        for origin in ("", "http://scanner.invalid", "https://user@scanner.invalid", "https://scanner.invalid/path", "https://scanner.invalid/?query=y", "https://scanner.invalid/#frag"):
            with patch.dict(os.environ, {"VERIFYD_UPLOAD_SCANNER_ORIGIN": origin}):
                with self.assertRaises(HTTPException) as cm:
                    await gate.require_bytes_scan(FLOW, PAYLOAD)
                self.assertEqual(cm.exception.status_code, 503)

    async def test_transport_no_redirect_no_proxy_and_exact_body(self):
        os.environ.update({FLAG: "1", "VERIFYD_UPLOAD_SCANNER_ORIGIN": "https://scanner.invalid", "VERIFYD_UPLOAD_SCANNER_TOKEN": "x" * 48})
        real_client = httpx.AsyncClient
        for status, content, expected in [(200, verdict(), True), (302, verdict(), False), (503, verdict(), False), (200, {"padding": "x" * 5000, **verdict()}, False)]:
            async def handler(request):
                self.assertEqual(str(request.url), "https://scanner.invalid/v1/scan")
                self.assertEqual(request.content, PAYLOAD)
                self.assertEqual(request.headers["content-length"], str(len(PAYLOAD)))
                self.assertEqual(request.headers["authorization"], "Bearer " + "x" * 48)
                return httpx.Response(status, json=content, headers={"Location": "https://untrusted.invalid"}, stream=httpx.ByteStream(__import__('json').dumps(content).encode()))
            def factory(**kwargs):
                self.assertFalse(kwargs["trust_env"])
                self.assertFalse(kwargs["follow_redirects"])
                self.assertTrue(kwargs["verify"].check_hostname)
                return real_client(transport=httpx.MockTransport(handler), **kwargs)
            with patch.object(httpx, "AsyncClient", side_effect=factory):
                if expected:
                    self.assertTrue(await gate.require_bytes_scan(FLOW, PAYLOAD))
                else:
                    with self.assertRaises(HTTPException):
                        await gate.require_bytes_scan(FLOW, PAYLOAD)


class PlacementTests(unittest.TestCase):
    def test_disabled_gate_imports_without_httpx(self):
        code = """import builtins, asyncio
real_import=builtins.__import__
def guarded(name,*a,**k):
    if name == 'httpx': raise ImportError('transport intentionally unavailable')
    return real_import(name,*a,**k)
builtins.__import__=guarded
import upload_scan_gate
assert asyncio.run(upload_scan_gate.require_bytes_scan('PROFILE_MEDIA', b'test')) is False
"""
        result=subprocess.run([sys.executable, '-c', code], cwd=ROOT, env={**os.environ, 'VERIFYD_UPLOAD_SCAN_PROFILE_MEDIA':'0'}, capture_output=True, text=True)
        self.assertEqual(result.returncode,0,result.stderr)

    def test_gate_is_before_parser_or_storage_and_after_authentication_where_available(self):
        # Structural contract: new gates sit inside each named route, before
        # the existing parser, durable write or enqueue, not after delivery.
        rules = [
            ("trust_voice_attachments.py", "send_attachment", "CIRCLE_ATTACHMENT", "_require_message_allowed", "validate_attachment_content"),
            ("trust_voice_circle_email.py", "upload_file", "CIRCLE_EMAIL", "_identity_from_bearer", "validate_attachment_content"),
            ("trust_voice_profile_media.py", "upload_profile_media", "PROFILE_MEDIA", "_identity_from_bearer", "_normalize_image"),
            ("trust_voice_voicemail_greetings.py", "upload_my_greeting_audio", "VOICEMAIL_GREETING", "_owner", "validate_attachment_content"),
            ("trust_voice_classroom_quarantine.py", "upload", "CLASSROOM_QUARANTINE", "_member", "check_signature"),
            ("trust_voice_school_roster_documents.py", "parse_school_roster_document", "SAFETY_ROSTER_DOCUMENT", "_school_admin", "_docx_rows"),
            ("main.py", "upload", "VIDEO", "open_upload_exclusive", "enqueue_upload"),
            ("main.py", "upload_photo", "PHOTO", "open_upload_exclusive", "enqueue_photo_upload"),
            ("main.py", "upload_audio", "AUDIO", "open_upload_exclusive", "enqueue_audio_upload"),
            ("main.py", "_upload_trust_desk_zip", "DOCS_BULK", "open_upload_exclusive", "enqueue_trust_desk_zip"),
            ("main.py", "upload_trust_mail", "TRUST_MAIL", "open_upload_exclusive", "enqueue_trust_mail_upload"),
            ("main.py", "upload_document", "DOCUMENT", "open_upload_exclusive", "_uploaded_pdf_has_verifyd_seal"),
            ("main.py", "verify_document_seal", "VERIFY_SEAL", "open_upload_exclusive", "verify_secure_seal_pdf"),
        ]
        # Widget function name is discovered from the exact existing route AST.
        trees={name:ast.parse((ROOT/name).read_text()) for name, *_ in rules}
        widget = next(n.name for n in ast.walk(trees['main.py']) if isinstance(n, ast.AsyncFunctionDef) and any(isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id=="require_path_scan" and isinstance(c.args[0], ast.Constant) and c.args[0].value=="WIDGET_VIDEO" for c in ast.walk(n)))
        rules.append(("main.py", widget, "WIDGET_VIDEO", "open_upload_exclusive", "enqueue_upload"))
        for filename, function, flow, before, after in rules:
            with self.subTest(flow=flow):
                node=next(n for n in trees[filename].body if isinstance(n, ast.AsyncFunctionDef) and n.name==function)
                calls=[n for n in ast.walk(node) if isinstance(n, ast.Call) and isinstance(n.func,ast.Name)]
                scans=[n for n in calls if n.func.id in {"require_path_scan","require_bytes_scan"}]
                self.assertEqual(len(scans),1)
                self.assertEqual(scans[0].args[0].value,flow)
                self.assertLess(min(n.lineno for n in calls if n.func.id==before),scans[0].lineno)
                self.assertLess(scans[0].lineno,min(n.lineno for n in calls if n.func.id==after))
        # A separately authorized operator-only maintenance lane is not a
        # public upload route. Preserve exact coverage for all actual routes.
        self.assertEqual({r[2] for r in rules}|{"LEGACY_R2_AUDIT"},gate.FLOWS)
        audit=ast.parse((ROOT/"upload_scanner/legacy_r2_audit.py").read_text())
        self.assertFalse(any(isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))
                             and n.decorator_list for n in audit.body))
        self.assertTrue(any(isinstance(n,ast.If) and ast.unparse(n.test)=="__name__ == '__main__'"
                            for n in audit.body))


if __name__ == "__main__":
    unittest.main()
