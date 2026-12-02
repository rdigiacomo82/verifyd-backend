"""Run candidate's real API against disposable local database; no provider credentials."""
import os
import unittest
from unittest.mock import patch
from urllib.parse import urlparse

u = urlparse(os.environ.get("DATABASE_URL", ""))
if u.hostname != "127.0.0.1" or u.path != "/verifyd_legacy_ci":
    raise RuntimeError("Refusing non-local database")
for name in ("RESEND_API_KEY","TWILIO_AUTH_TOKEN","OPENAI_API_KEY","LIVEKIT_API_KEY","AWS_ACCESS_KEY_ID","GOOGLE_APPLICATION_CREDENTIALS","PAYPAL_CLIENT_SECRET"):
    if os.environ.get(name):
        raise RuntimeError("Unexpected provider credential: " + name)

from fastapi.testclient import TestClient
import main
import database


class FullAppSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = TestClient(main.app)
        cls.client = cls.ctx.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.ctx.__exit__(None,None,None)
        database.close_db_pool()

    def test_health_and_admin_transition(self):
        self.assertEqual(self.client.get("/health").json(), {"status":"ok"})
        self.assertEqual(self.client.get("/admin-data/").status_code,401)
        self.assertEqual(self.client.get("/admin-data/",headers={"X-VeriFYD-Admin-Key":"incorrect"}).status_code,401)
        for kwargs in ({"params":{"key":"synthetic-ci-admin"}},{"headers":{"X-VeriFYD-Admin-Key":"synthetic-ci-admin"}}):
            res=self.client.get("/admin-data/",**kwargs)
            self.assertEqual(res.status_code,200,res.text)
            self.assertIn("summary",res.json())
        self.assertEqual(self.client.get("/admin-data/",params={"key":"synthetic-ci-admin"},headers={"X-VeriFYD-Admin-Key":"incorrect"}).status_code,401)

    def test_actual_legacy_otp_routes(self):
        email="synthetic-main@example.invalid"
        with patch.object(main,"_email_typo_json",return_value=None),patch.object(main,"_verify_email_deliverable",return_value=(True,"")),patch.object(main,"send_otp_email",return_value=True) as mail:
            response=self.client.post("/send-otp/",data={"email":email})
            self.assertEqual(response.status_code,200,response.text)
            self.assertEqual(response.json()["status"],"sent")
            mail.assert_called_once()
            code=mail.call_args.args[1]
        with patch.object(main,"_email_typo_json",return_value=None):
            response=self.client.post("/verify-otp/",data={"email":email,"code":code})
            self.assertEqual(response.status_code,200,response.text)
            self.assertEqual(response.json()["status"],"verified")
        self.assertTrue(database.is_email_verified(email))

    def test_route_registration_and_unauthorized_callbacks(self):
        schema=self.client.get("/openapi.json")
        self.assertEqual(schema.status_code,200,schema.text[:300])
        paths=schema.json()["paths"]
        for route in ("/health","/admin-data/","/trust-desk/upload-zip/","/twilio/status-callback/","/twilio/sms-webhook/"):
            self.assertIn(route,paths)
        self.assertEqual(self.client.post("/twilio/status-callback/",data={"MessageSid":"SM_SYNTHETIC"}).status_code,403)


if __name__=="__main__":
    unittest.main(verbosity=2)
