"""Offline worker tests against Circle's router with a fake Apple SDK and DB."""
from contextlib import redirect_stdout
from datetime import datetime, timezone
from io import StringIO
import os
from pathlib import Path
import sys
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import MagicMock, patch

import circle_apple_reconcile as worker

with patch.dict(sys.modules, {"database": Obj(get_db=MagicMock()),
                             "trust_voice_messages": Obj(_identity_from_bearer=MagicMock())}):
    import trust_voice_circle_apple_iap as iap


class TestCircleAppleReconcile(unittest.TestCase):
    def setUp(self):
        self.client, self.verifier = MagicMock(), MagicMock()
        self.fetch = self.client.get_all_subscription_statuses
        self.factory = MagicMock(return_value=self.client)
        self.env = {
            "VERIFYD_CIRCLE_APPLE_IAP_ENABLED": "1",
            "VERIFYD_CIRCLE_APPLE_RECONCILE_ENVIRONMENT": "Production",
            "VERIFYD_CIRCLE_APPLE_RECONCILE_MODE": "apply",
            "VERIFYD_CIRCLE_APPLE_SERVER_KEY_PATH": str(Path(__file__).resolve()),
            "VERIFYD_CIRCLE_APPLE_SERVER_KEY_ID": "fake-id",
            "VERIFYD_CIRCLE_APPLE_SERVER_ISSUER_ID": "fake-issuer",
        }
        self.db = MagicMock()
        self.cur = self.db.return_value.__enter__.return_value.cursor.return_value
        self.cur.rowcount = 1
        self.row = {"circle_identity_id": "owner-a", "original_transaction_id": "12345678"}
        self.cur.fetchall.return_value = [self.row]
        self.cur.fetchone.side_effect = [self.row, None, None]
        for p in (
            patch.dict(os.environ, self.env, clear=True),
            patch.dict(sys.modules, {
                "trust_voice_circle_apple_iap": iap,
                "appstoreserverlibrary.api_client": Obj(AppStoreServerAPIClient=self.factory),
                "appstoreserverlibrary.models.Environment": Obj(Environment=str),
            }),
            patch.object(Path, "read_bytes", return_value=b"fake-key"),
            patch.object(iap, "get_db", self.db),
            patch.object(iap, "_verifier", return_value=self.verifier),
        ):
            p.start()
            self.addCleanup(p.stop)
        self.now = int(datetime.now(timezone.utc).timestamp() * 1000)
        common = dict(environment="Production", originalTransactionId="12345678",
                      productId=iap.PRODUCT, signedDate=self.now)
        self.tx = Obj(**common, bundleId=iap.BUNDLE, transactionId="87654321",
                      expiresDate=self.now + 3600000, inAppOwnershipType="PURCHASED",
                      revocationDate=None)
        self.renewal = Obj(**common)
        self.verifier.verify_and_decode_signed_transaction.return_value = self.tx
        self.verifier.verify_and_decode_renewal_info.return_value = self.renewal
        self.item = Obj(originalTransactionId="12345678", signedTransactionInfo="signed-tx",
                        signedRenewalInfo="signed-renewal", status=1)
        self.result = Obj(bundleId=iap.BUNDLE, appAppleId=iap.APPLE_APP_ID,
                          environment="Production", data=[Obj(lastTransactions=[
                              Obj(originalTransactionId="unrelated"), self.item])])
        self.fetch.return_value = self.result

    def run_job(self, code):
        output = StringIO()
        with redirect_stdout(output):
            self.assertEqual(worker.main(), code)
        for text in ("owner-a", "12345678", "87654321", "signed-tx", "fake-key", "private"):
            self.assertNotIn(text, output.getvalue())
        return output.getvalue()

    def writes(self, table="circle_apple_subscription_transactions"):
        return [args[1] for args, _ in self.cur.execute.call_args_list
                if "INSERT INTO " + table in args[0]]

    def test_disabled_and_invalid_modes_make_no_requests(self):
        with patch.dict(os.environ, {}, clear=True):
            self.run_job(0)
        for key, value in (("RECONCILE_MODE", "other"), ("RECONCILE_ENVIRONMENT", "Xcode"),
                           ("IAP_ENABLED", "0"), ("SERVER_KEY_PATH", "relative")):
            with patch.dict(os.environ, {"VERIFYD_CIRCLE_APPLE_" + key: value}):
                self.run_job(2)
        self.factory.assert_not_called()
        self.db.assert_not_called()

    def test_check_mode_only_reads_and_verifies_both_jws(self):
        os.environ["VERIFYD_CIRCLE_APPLE_RECONCILE_MODE"] = "check"
        self.assertIn("written=0", self.run_job(0))
        self.fetch.assert_called_once_with("12345678")
        self.verifier.verify_and_decode_signed_transaction.assert_called_once_with("signed-tx")
        self.verifier.verify_and_decode_renewal_info.assert_called_once_with("signed-renewal")
        self.assertEqual(self.cur.execute.call_count, 1)

    def test_renewal_uses_original_lock_and_existing_owner(self):
        self.assertIn("written=1", self.run_job(0))
        self.factory.assert_called_once_with(b"fake-key", "fake-id", "fake-issuer",
                                             iap.BUNDLE, "Production")
        self.assertEqual(self.cur.execute.call_args_list[1].args[1],
                         ("apple-iap:Production:12345678",))
        self.assertIn("FOR UPDATE OF o", self.cur.execute.call_args_list[2].args[0])
        self.assertFalse(self.writes("circle_apple_subscription_owners"))
        self.assertEqual(self.writes()[0][:6], ("Production", "87654321", "12345678",
                                               "owner-a", iap.PRODUCT, iap.BUNDLE))
        self.assertFalse(self.writes()[0][-1])

    def test_duplicate_no_op_and_stored_owner_or_expiry_conflicts_rejected(self):
        stored = dict(self.row, ownership_type="PURCHASED", revoked=False,
                      expires_at=datetime.fromtimestamp(self.tx.expiresDate / 1000, tz=timezone.utc))
        self.cur.fetchone.side_effect = [self.row, None, stored]
        self.assertIn("written=0", self.run_job(0))
        for key, value in (("circle_identity_id", "other"), ("original_transaction_id", "other"),
                           ("expires_at", None), ("revoked", True), ("ownership_type", "FAMILY_SHARED")):
            self.cur.fetchone.side_effect = [self.row, None, dict(stored, **{key: value})]
            self.run_job(1)
        self.assertFalse(self.writes())

    def test_refund_and_family_revoke_use_signed_event_time(self):
        self.item.status, self.tx.revocationDate = 5, self.now - 5000
        for ownership, event in (("PURCHASED", "REFUND"), ("FAMILY_SHARED", "REVOKE")):
            self.tx.inAppOwnershipType = ownership
            self.cur.fetchone.side_effect = [self.row, None, None]
            self.run_job(0)
            self.assertEqual(self.writes("circle_apple_subscription_lifecycle")[-1][-2:],
                             (event, self.now - 5000))
            self.assertTrue(self.writes("circle_apple_subscription_revocations"))
            self.assertTrue(self.writes()[-1][-1])

    def test_older_refund_cannot_override_newer_reversal(self):
        self.item.status, self.tx.revocationDate = 5, self.now - 5000
        self.cur.fetchone.side_effect = [self.row, dict(event_type="REFUND_REVERSED",
            original_transaction_id="12345678", signed_date=self.now - 1000)]
        self.assertIn("written=0", self.run_job(0))
        self.assertFalse(self.writes())
        self.assertFalse(self.writes("circle_apple_subscription_revocations"))

    def test_missing_changed_or_revoked_owner_prevents_grant(self):
        for rows in ([None], [dict(circle_identity_id="other")], [self.row, {"revoked": True}]):
            self.cur.fetchone.side_effect = rows
            self.run_job(1)
        self.assertFalse(self.writes())

    def test_bad_status_or_signature_cannot_grant_or_revoke(self):
        for obj, name, value in (
            (self.result, "bundleId", "other"), (self.result, "appAppleId", None),
            (self.result, "environment", "Sandbox"), (self.result, "data", []),
            (self.result, "data", self.result.data * 2), (self.item, "signedRenewalInfo", ""),
            (self.item, "status", 3), (self.item, "status", 4), (self.item, "status", 5),
            (self.item, "status", None), (self.item, "status", True), (self.tx, "transactionId", ""),
            (self.tx, "bundleId", "other"), (self.tx, "revocationDate", self.now),
            (self.tx, "expiresDate", self.now - 1), (self.tx, "inAppOwnershipType", "unknown"),
            *((part, field, val) for part in (self.tx, self.renewal) for field, val in (
                ("environment", "Sandbox"), ("productId", "other"),
                ("originalTransactionId", "other"), ("signedDate", None))),
        ):
            with self.subTest(field=name, value=value), patch.object(obj, name, value):
                self.run_job(1)
        for fn in (self.verifier.verify_and_decode_signed_transaction,
                   self.verifier.verify_and_decode_renewal_info):
            fn.side_effect = ValueError("private")
            self.run_job(1)
            fn.side_effect = None
        self.assertFalse(self.writes())
        self.assertFalse(self.writes("circle_apple_subscription_revocations"))

    def test_sandbox_only_explicitly_allowlisted_and_no_production_fallback(self):
        os.environ.update(VERIFYD_CIRCLE_APPLE_IAP_ENABLED="0",
                          VERIFYD_CIRCLE_APPLE_REVIEW_SANDBOX_ENABLED="1")
        self.run_job(2)
        os.environ["VERIFYD_CIRCLE_APPLE_RECONCILE_ENVIRONMENT"] = "Sandbox"
        self.run_job(2)
        os.environ["VERIFYD_CIRCLE_APPLE_IAP_SANDBOX_ACCOUNT_IDS"] = "other"
        self.assertIn("checked=0", self.run_job(0))
        self.fetch.assert_not_called()
        os.environ["VERIFYD_CIRCLE_APPLE_IAP_SANDBOX_ACCOUNT_IDS"] = "owner-a"
        self.run_job(1)  # Production envelope rejected.
        self.result.environment = self.tx.environment = self.renewal.environment = "Sandbox"
        self.result.appAppleId = None
        self.run_job(0)
        self.assertEqual(self.writes()[0][0], "Sandbox")
        self.assertTrue(all(c.args[-1] == "Sandbox" for c in self.factory.call_args_list))

    def test_expired_and_billing_retry_cannot_extend_expiration(self):
        self.tx.expiresDate = self.now - 30000
        for status in (2, 3):
            self.cur.fetchone.side_effect = [self.row, None, None]
            self.item.status = status
            self.run_job(0)
            self.assertLess(self.writes()[-1][-2], datetime.now(timezone.utc))

    def test_empty_owners_no_requests_and_rate_limit_aborts_without_logging(self):
        self.cur.fetchall.return_value = []
        self.assertIn("checked=0", self.run_job(0))
        self.fetch.assert_not_called()
        self.cur.fetchall.return_value = [self.row, self.row]
        failure = RuntimeError("private signed-tx")
        failure.http_status_code = 429
        self.fetch.side_effect = failure
        self.assertIn("checked=1", self.run_job(1))
        self.fetch.assert_called_once()
        self.assertFalse(self.writes())
