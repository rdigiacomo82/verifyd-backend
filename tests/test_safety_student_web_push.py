import os
import unittest
from unittest.mock import patch, Mock
from fastapi import HTTPException
import trust_voice_push as m

class StudentWebPush(unittest.TestCase):
    def payload(self, endpoint):
        import base64
        enc=lambda b:base64.urlsafe_b64encode(b).decode().rstrip("=")
        return m.PushSubscriptionPayload(endpoint=endpoint,keys={"p256dh":enc(b"\x04"+b"x"*64),"auth":enc(b"a"*16)})
    def test_provider_allowlist(self):
        for url in ["https://fcm.googleapis.com/fcm/send/example","https://web.push.apple.com/abc","https://updates.push.services.mozilla.com/wpush/v2/a"]:
            self.assertEqual(m._student_endpoint(self.payload(url)),url)
        for url in ["https://127.0.0.1/private","https://fcm.googleapis.com.evil.test/push","https://fcm.googleapis.com:444/push","https://user@fcm.googleapis.com/push","https://evil.test/push"]:
            with self.assertRaises(HTTPException):m._student_endpoint(self.payload(url))
    def test_explicit_scope(self):
        with patch.dict(os.environ,{"VERIFYD_SAFETY_STUDENT_WEB_PUSH_ENABLED":"true","VERIFYD_SAFETY_STUDENT_WEB_PUSH_SCHOOL_IDS":"school-a,*"},clear=True):
            self.assertTrue(m._student_push_enabled("school-a"))
            self.assertFalse(m._student_push_enabled("school-b"))
        with patch.dict(os.environ,{},clear=True):
            self.assertFalse(m._student_push_enabled("school-a"))
    def test_revoked_or_wrong_school_fails_closed(self):
        with patch.object(m,"_student_push_enabled",return_value=True),patch("trust_voice_school_student_device._session_by_digest",side_effect=HTTPException(401)),patch.object(m,"get_db") as db:
            self.assertFalse(m._student_subscription_current({"student_session_hash":"synthetic"},"student","school-a"))
            db.assert_not_called()
        with patch.object(m,"_student_push_enabled",return_value=True),patch("trust_voice_school_student_device._session_by_digest",return_value={"school_id":"school-b","student_id":"student"}),patch.object(m,"get_db") as db:
            self.assertFalse(m._student_subscription_current({"student_session_hash":"synthetic"},"student","school-a"))
            db.assert_not_called()
    def test_disabled_registry_never_reads(self):
        with patch.object(m,"_student_push_enabled",return_value=False),patch.object(m,"get_db") as db:
            self.assertEqual(m._student_subscriptions("student","school-a"),[])
            db.assert_not_called()
