"""Synthetic-only tests for the separate opt-in Lens installer policy hold."""
import os
import unittest
from unittest.mock import MagicMock, patch

from fastapi import HTTPException
from upload_scanner import legacy_delivery_guard as guard
import storage


class LensInstallerHold(unittest.TestCase):
    def setUp(self):
        self.flags = patch.dict(os.environ, {guard.LENS_FLAG: "1"})
        self.flags.start()
        self.addCleanup(self.flags.stop)
        self.bucket = "verifyd-videos"
        self.key = storage.LENS_INSTALLER_KEY
        self.connect = MagicMock()
        self.cursor = self.connect.return_value.__enter__.return_value.cursor.return_value.__enter__.return_value
        self.cursor.fetchone.return_value = None
        self.client = MagicMock()
        self.client.generate_presigned_url.return_value = "synthetic-link"

    def check(self):
        return guard.check_lens_installer_delivery(self.bucket, self.key, connect=self.connect)

    def download(self):
        with patch.object(storage, "LENS_BUCKET", self.bucket), \
             patch.object(storage, "lens_installer_exists", return_value=True), \
             patch.object(storage, "_get_client", return_value=self.client), \
             patch.object(guard, "check_lens_installer_delivery", side_effect=lambda b,k: guard_check(b,k,connect=self.connect)):
            return storage.get_lens_installer_download_url(99999)

    def test_held_key_no_presigning(self):
        self.cursor.fetchone.return_value = (1,)
        with self.assertRaises(HTTPException) as exc:
            self.download()
        self.assertEqual(exc.exception.status_code, 422)
        self.client.generate_presigned_url.assert_not_called()
        self.assertEqual(self.cursor.execute.call_args.args[1], (self.bucket, guard.key_hash(self.key)))

    def test_unblocked_retains_bounded_expiry(self):
        self.assertEqual(self.download(), "synthetic-link")
        self.assertEqual(self.client.generate_presigned_url.call_args.kwargs["ExpiresIn"], 900)

    def test_lookup_failure_denies_before_presigning(self):
        self.cursor.execute.side_effect = RuntimeError("synthetic unavailable")
        with self.assertRaises(HTTPException) as exc:
            self.download()
        self.assertEqual(exc.exception.status_code, 503)
        self.client.generate_presigned_url.assert_not_called()

    def test_default_off_does_not_access_db(self):
        with patch.dict(os.environ, {guard.LENS_FLAG: "0"}):
            self.assertEqual(self.download(), "synthetic-link")
            self.connect.assert_not_called()

    def test_unknown_bucket_and_key_fail_closed_when_enabled(self):
        for bucket, key in [("synthetic-other", self.key), (self.bucket, "lens/other.exe")]:
            with self.assertRaises(HTTPException) as exc:
                guard_check(bucket, key, connect=self.connect)
            self.assertEqual(exc.exception.status_code, 503)
        self.connect.assert_not_called()


guard_check = guard.check_lens_installer_delivery


class LensDownloadRoute(unittest.IsolatedAsyncioTestCase):
    """Exercise the actual route body without importing the production app."""
    def setUp(self):
        import ast
        from pathlib import Path
        from fastapi import Request
        from fastapi.responses import JSONResponse
        source = Path(__file__).resolve().parents[1] / "main.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        route, = [node for node in tree.body if isinstance(node, ast.AsyncFunctionDef)
                  and node.name == "lens_download"]
        route.decorator_list = []
        self.entitlement = MagicMock(return_value={"buyer_email": "synthetic@example.invalid"})
        namespace = {"Request": Request, "JSONResponse": JSONResponse,
                     "HTTPException": HTTPException, "log": MagicMock(),
                     "get_lens_entitlement": self.entitlement}
        exec(compile(ast.Module(body=[route], type_ignores=[]), str(source), "exec"), namespace)
        self.route = namespace["lens_download"]

    async def invoke(self, token="synthetic-entitlement", failure=None):
        from unittest.mock import AsyncMock
        request = MagicMock()
        request.json = AsyncMock(return_value={"entitlement_token": token})
        self.signer = MagicMock(return_value="synthetic-link", side_effect=failure)
        with patch.object(storage, "get_lens_installer_info",
                          return_value={"available": True, "version": "synthetic"}), \
             patch.object(storage, "get_lens_installer_download_url", self.signer):
            return await self.route(request)

    async def test_policy_and_unavailable_status_propagate(self):
        for status in (422, 503):
            with self.subTest(status=status):
                with self.assertRaises(HTTPException) as exc:
                    await self.invoke(failure=HTTPException(status, "Synthetic policy decision"))
                self.assertEqual(exc.exception.status_code, status)

    async def test_invalid_entitlement_never_signs(self):
        self.entitlement.return_value = None
        response = await self.invoke()
        self.assertEqual(response.status_code, 404)
        self.signer.assert_not_called()

    async def test_authorized_control_returns_existing_contract(self):
        import json
        response = await self.invoke()
        self.assertEqual(response.status_code, 200)
        body = json.loads(response.body)
        self.assertEqual(body["download_url"], "synthetic-link")
        self.assertEqual(body["expires_in"], 600)
        self.signer.assert_called_once_with(expires=600)


if __name__ == "__main__":
    unittest.main()
