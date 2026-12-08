from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from unittest import TestCase
from unittest.mock import MagicMock, Mock, patch
from uuid import uuid4
import os
import sys

from fastapi import HTTPException
from trust_voice_school_call_delivery import CallDevice, deliver, device_identity
from trust_voice_school_call_invites import call_actor


class SchoolCallDeliveryTests(TestCase):
    def setUp(self):
        self.cur = MagicMock()
        @contextmanager
        def db():
            yield Mock(cursor=Mock(return_value=self.cur))
        cipher = Mock()
        cipher.decrypt.return_value = b"synthetic-token"
        self.modules = {
            "database": Mock(get_db=db),
            "trust_voice_native_calls": Mock(_provider_token=Mock(return_value="test"), _token_cipher=Mock(return_value=cipher)),
            "trust_voice_android_calls": Mock(_access_token=Mock(return_value="test")),
            "trust_voice_school_student_device": Mock(),
        }
        self.enterContext(patch.dict(sys.modules,self.modules))
        self.enterContext(patch.dict(os.environ,{"VERIFYD_SAFETY_FCM_PROJECT_ID":"test-project"}))
        self.http = self.enterContext(patch("httpx.Client")).return_value.__enter__.return_value
        self.allowed = self.enterContext(patch("trust_voice_school_call_delivery.check_participants"))
        self.call = dict(caller="caller", recipient="recipient", response_room_id=None, media="video",
                         expires_at=datetime.now(timezone.utc)+timedelta(seconds=28))
        self.cur.fetchone.return_value = self.call
        self.devices = [dict(transport=t, ciphertext="synthetic",student=False) for t in ("fcm","voip-production","voip-sandbox")]
        self.cur.fetchall.return_value = self.devices

    def test_native_push_types_and_nonidentifying_payload(self):
        cid=uuid4()
        deliver("school",cid)
        calls=self.http.post.call_args_list
        self.assertEqual(len(calls),3)
        android = calls[0].kwargs["json"]["message"]
        self.assertEqual(android["data"]["type"],"school_call")
        self.assertEqual(android["android"]["restricted_package_name"],"com.verifyd.safety")
        for index,host in [(1,"api.push.apple.com"),(2,"api.sandbox.push.apple.com")]:
            self.assertIn(host,calls[index].args[0])
            self.assertEqual(calls[index].kwargs["headers"]["apns-push-type"],"voip")
            self.assertEqual(calls[index].kwargs["headers"]["apns-topic"],"com.verifyd.safety.voip")
        self.assertEqual(set(android["data"]),{"type","school","call_id","media","expires_at"})
        self.assertEqual(android["data"]["call_id"],str(cid))
        self.allowed.assert_called_once()

    def test_expired_or_cancelled_call_does_not_ring(self):
        self.cur.fetchone.return_value=None
        deliver("school",uuid4())
        self.http.post.assert_not_called()

    def test_revoked_student_device_does_not_ring(self):
        self.devices[:] = [dict(transport="fcm",ciphertext="synthetic",student=True,session_ref="ref")]
        self.modules["trust_voice_school_student_device"]._session_by_digest.side_effect=HTTPException(401)
        deliver("school",uuid4())
        self.http.post.assert_not_called()

    def test_revoked_device_cannot_accept(self):
        self.cur.fetchone.return_value=None
        with self.assertRaises(HTTPException) as error:
            device_identity("school","a"*64)
        self.assertEqual(error.exception.status_code,401)

    def test_mixed_credentials_never_authorize(self):
        with self.assertRaises(HTTPException):
            call_actor("school","Bearer adult",None,"a"*64)

    def test_alert_transport_cannot_be_registered(self):
        from pydantic import ValidationError
        with self.assertRaises(ValidationError):
            CallDevice(transport="apns-production",token="a"*64)
