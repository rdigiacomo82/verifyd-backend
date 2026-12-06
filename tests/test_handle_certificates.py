import unittest
from unittest.mock import Mock, patch
from fastapi import HTTPException, Response
import trust_voice_handle_certificates as cert

class CertificateTests(unittest.TestCase):
    def test_default_off(self):
        with patch.dict("os.environ", {}, clear=True):
            cur=Mock()
            self.assertIsNone(cert.issue(cur,"identity"))
            cur.execute.assert_not_called()

    def test_public_fields_only(self):
        row={"reference":"VFHD-"+"a"*43,"handle_lower":"tester",
             "registered_at":"2026-12-01","issued_at":"2026-12-06",
             "email":"private@example.com","identity_id":"private"}
        result=cert.public_record(row)
        self.assertNotIn("email",result)
        self.assertNotIn("identity_id",result)
        self.assertEqual(result["handle"],"@tester")

    def test_invalid_reference(self):
        with patch.object(cert,"enabled",return_value=True), patch.object(cert,"get_db") as db:
            with self.assertRaises(HTTPException) as exc:
                cert.verify_certificate("tester",Response())
            self.assertEqual(exc.exception.status_code,404)
            db.assert_not_called()

    def test_deleted_identity_not_issued(self):
        cur=Mock()
        cur.fetchone.return_value={"status":"deleted","email_verified":False}
        with patch.object(cert,"enabled",return_value=True):
            with self.assertRaises(HTTPException):
                cert.issue(cur,"deleted")
        self.assertEqual(cur.execute.call_count,1)

    def test_existing_certificate_returned(self):
        cur=Mock()
        existing={"reference":"VFHD-"+"a"*43,"handle_lower":"tester",
                  "registered_at":"2026-12-01","issued_at":"2026-12-06"}
        cur.fetchone.side_effect=[{"status":"active","email_verified":True,
                     "handle_lower":"tester","created_at":"2026-12-01"},existing]
        with patch.object(cert,"enabled",return_value=True):
            self.assertEqual(cert.issue(cur,"identity")["reference"],existing["reference"])

if __name__=="__main__":
    unittest.main()
