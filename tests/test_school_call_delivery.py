from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from unittest import TestCase
from unittest.mock import MagicMock, Mock, patch
from uuid import uuid4
import os
import sys

from fastapi import HTTPException
from trust_voice_school_call_delivery import CallDevice, deliver, device_identity, _fcm_unregistered, _remove_unregistered_fcm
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

    def test_provider_error_category_is_allowlisted(self):
        from trust_voice_school_call_delivery import fcm_error_category
        for code in ("UNREGISTERED", "SENDER_ID_MISMATCH", "INVALID_ARGUMENT"):
            response = Mock()
            response.json.return_value = {"error": {"status": "NOT_FOUND",
                "message": "private token", "details": [
                    {"@type": "type.googleapis.com/google.firebase.fcm.v1.FcmError", "errorCode": code}]}}
            self.assertEqual(fcm_error_category(response), code)
        response.json.return_value = {"error": {"status": "NOT_FOUND", "message": "private token"}}
        self.assertEqual(fcm_error_category(response), "NOT_FOUND")
        response.json.return_value = {"error": {"status": "private token", "details": [
            {"@type": "type.googleapis.com/google.firebase.fcm.v1.FcmError", "errorCode": "private token"}]}}
        self.assertEqual(fcm_error_category(response), "UNKNOWN")
        response.json.side_effect = ValueError()
        self.assertEqual(fcm_error_category(response), "UNKNOWN")

    def test_rejected_fcm_logs_category_without_provider_body(self):
        self.cur.fetchall.return_value = [dict(self.devices[0], installation=uuid4(), identity_id="recipient", session_ref="session", digest="invalid", credential_hash="old")]
        self.http.post.return_value = Mock(is_success=False, status_code=404)
        self.http.post.return_value.json.return_value = {"error": {"message": "private token",
            "details": [{"@type": "type.googleapis.com/google.firebase.fcm.v1.FcmError",
                         "errorCode": "UNREGISTERED"}]}}
        with self.assertLogs("trust_voice_school_call_delivery", level="WARNING") as logs:
            deliver("school", uuid4())
        self.assertIn("category=UNREGISTERED", " ".join(logs.output))
        self.assertNotIn("private token", " ".join(logs.output))

    def test_fcm_only_explicit_unregistered_cleans_exact_snapshot(self):
        device = dict(transport="fcm",ciphertext="synthetic",student=False,
                      installation=uuid4(),identity_id="recipient",session_ref="session",
                      digest="old-digest",credential_hash="old-credential")
        self.cur.fetchall.return_value=[device]
        result=Mock(is_success=False,status_code=404)
        result.json.return_value={"error":{"details":[{"@type":"type.googleapis.com/google.firebase.fcm.v1.FcmError","errorCode":"UNREGISTERED"}]}}
        self.http.post.return_value=result
        self.cur.rowcount=1
        deliver("school",uuid4())
        deletes=[c for c in self.cur.execute.call_args_list if "DELETE FROM verifyd_school_call_devices" in c.args[0]]
        self.assertEqual(len(deletes),1)
        self.assertEqual(deletes[0].args[1],("school",str(device["installation"]),"recipient","session","old-digest","old-credential"))
        self.assertIn("credential_hash=%s",deletes[0].args[0])
        self.assertIn("digest=%s",deletes[0].args[0])

    def test_ambiguous_404_and_transient_response_never_remove_device(self):
        for status, payload in [(404,{"error":{"status":"NOT_FOUND"}}),
                                (403,{"error":{"details":[{"@type":"type.googleapis.com/google.firebase.fcm.v1.FcmError","errorCode":"UNREGISTERED"}]}}),
                                (503,{})]:
            result=Mock(status_code=status,is_success=False)
            result.json.return_value=payload
            self.assertFalse(_fcm_unregistered(result))
        self.cur.fetchall.return_value=[dict(transport="fcm",ciphertext="synthetic",student=False)]
        self.http.post.return_value=Mock(status_code=404,is_success=False,json=Mock(return_value={"error":{"status":"NOT_FOUND"}}))
        with patch("trust_voice_school_call_delivery._remove_unregistered_fcm") as cleanup:
            deliver("school",uuid4())
            cleanup.assert_not_called()

    def test_confirmed_invalid_fcm_digest_is_rejected_on_reenrollment(self):
        from trust_voice_school_call_delivery import check_fcm_registration
        self.cur.fetchone.return_value={"present":1}
        with self.assertRaises(HTTPException) as err:
            check_fcm_registration(self.cur,"invalid-digest")
        self.assertEqual(err.exception.status_code,409)
        self.assertEqual(err.exception.detail["error"],"school_call_fcm_token_unregistered")
        self.cur.fetchone.return_value=None
        check_fcm_registration(self.cur,"new-digest")

    def test_invalid_token_marker_only_written_after_matching_delete(self):
        device=dict(installation=uuid4(),identity_id="recipient",session_ref="session",
                    digest="invalid-digest",credential_hash="old-credential")
        self.cur.rowcount=0
        self.assertFalse(_remove_unregistered_fcm("school",device))
        self.assertFalse(any("INSERT INTO verifyd_school_call_invalid_fcm" in c.args[0]
                             for c in self.cur.execute.call_args_list))
        self.cur.reset_mock()
        self.cur.rowcount=1
        self.assertTrue(_remove_unregistered_fcm("school",device))
        inserts=[c for c in self.cur.execute.call_args_list
                 if "INSERT INTO verifyd_school_call_invalid_fcm" in c.args[0]]
        self.assertEqual(len(inserts),1)
        self.assertEqual(inserts[0].args[1],("invalid-digest",))

    def test_delivery_trace_distinguishes_missing_invite_from_push_attempt(self):
        self.cur.fetchone.return_value = None
        with self.assertLogs("trust_voice_school_call_delivery", level="INFO") as logs:
            deliver("school", uuid4())
        joined = " ".join(logs.output)
        self.assertIn("stage=delivery_started", joined)
        self.assertIn("stage=delivery_skipped_not_ringing_or_expired", joined)
        self.http.post.assert_not_called()

    def test_delivery_failure_traces_exception_type_not_secret(self):
        self.cur.execute.side_effect = RuntimeError("synthetic confidential string")
        with self.assertLogs("trust_voice_school_call_delivery", level="INFO") as logs:
            with self.assertRaises(RuntimeError):
                deliver("school", uuid4())
        joined = " ".join(logs.output)
        self.assertIn("stage=delivery_failed_before_completion error_type=RuntimeError", joined)
        self.assertNotIn("synthetic confidential string", joined)

    def test_native_receipt_is_pilot_only_and_recipient_bound(self):
        from trust_voice_school_call_delivery import native_call_receipt, NativeCallReceipt
        cid=uuid4()
        event=NativeCallReceipt(stage="fcm_received_high")
        with patch("trust_voice_school_call_invites.test_call_school", return_value=False), patch("trust_voice_school_call_delivery.device_identity") as identity:
            with self.assertRaises(HTTPException) as err:
                native_call_receipt("school",cid,event,"credential")
            self.assertEqual(err.exception.status_code,404)
            identity.assert_not_called()
        with patch("trust_voice_school_call_invites.test_call_school", return_value=True), patch("trust_voice_school_call_delivery.device_identity", return_value="recipient"):
            self.cur.fetchone.return_value=None
            with self.assertRaises(HTTPException) as err:
                native_call_receipt("school",cid,event,"credential")
            self.assertEqual(err.exception.status_code,404)
            self.cur.fetchone.return_value={"caller":"caller","recipient":"recipient","response_room_id":None}
            self.cur.rowcount=1
            with self.assertLogs("trust_voice_school_call_delivery", level="WARNING") as logs:
                self.assertEqual(native_call_receipt("school",cid,event,"credential"),{"ok":True})
            self.assertIn("stage=native_fcm_received_high", " ".join(logs.output))
            self.assertNotIn("credential", " ".join(logs.output))
            self.allowed.assert_called_with(self.cur,"school","caller","recipient",None)

    def test_native_receipt_rejects_arbitrary_stage(self):
        from pydantic import ValidationError
        from trust_voice_school_call_delivery import NativeCallReceipt
        with self.assertRaises(ValidationError):
            NativeCallReceipt(stage="private token")

    def test_background_refresh_requires_pilot_and_live_grant(self):
        from trust_voice_school_call_delivery import BackgroundFcmRefresh, refresh_fcm
        body=BackgroundFcmRefresh(token="a"*48,previous_digest="b"*64)
        with patch("trust_voice_school_call_invites.test_call_school",return_value=False):
            with self.assertRaises(HTTPException) as err:
                refresh_fcm("school",uuid4(),body,"c"*64)
            self.assertEqual(err.exception.status_code,404)
        with patch("trust_voice_school_call_invites.test_call_school",return_value=True):
            self.cur.fetchone.return_value=None
            with self.assertRaises(HTTPException) as err:
                refresh_fcm("school",uuid4(),body,"c"*64)
            self.assertEqual(err.exception.status_code,401)
            self.assertTrue(any("revoked_at IS NULL" in c.args[0] for c in self.cur.execute.call_args_list))

    def test_background_refresh_recreates_removed_delivery_row_and_checks_cas(self):
        from trust_voice_school_call_delivery import BackgroundFcmRefresh, refresh_fcm, _secret_hash
        import json
        cid=uuid4()
        body=BackgroundFcmRefresh(token="a"*48,previous_digest="b"*64)
        grant={"identity_id":"recipient","session_ref":"session","digest":"b"*64}
        self.modules["trust_voice_native_calls"]._token_cipher.return_value.encrypt.return_value=b"encrypted"
        with patch("trust_voice_school_call_invites.test_call_school",return_value=True), patch("trust_voice_school_call_invites.authorized_call_role",return_value=("admin",None)), patch.dict(os.environ,{"VERIFYD_NATIVE_CALL_TOKEN_ENCRYPTION_KEY":"test-only"}):
            self.cur.fetchone.side_effect=[grant,None,None,None]
            result=refresh_fcm("school",cid,body,"c"*64)
            payload=json.loads(result.body)
            self.assertEqual(payload["token_digest"],_secret_hash(body.token))
            self.assertTrue(payload["registered"])
            self.assertNotIn("refresh_device",payload)
            self.assertTrue(any("INSERT INTO verifyd_school_call_devices" in c.args[0] for c in self.cur.execute.call_args_list))
            self.cur.reset_mock()
            self.cur.fetchone.side_effect=[dict(grant,digest="d"*64)]
            with self.assertRaises(HTTPException) as err:
                refresh_fcm("school",cid,body,"c"*64)
            self.assertEqual(err.exception.detail["error"],"fcm_refresh_stale")
            self.assertFalse(any("INSERT INTO verifyd_school_call_devices" in c.args[0] for c in self.cur.execute.call_args_list))

    def test_background_refresh_conflicting_device_is_not_taken_over(self):
        from trust_voice_school_call_delivery import BackgroundFcmRefresh, refresh_fcm
        body=BackgroundFcmRefresh(token="a"*48,previous_digest="b"*64)
        grant={"identity_id":"recipient","session_ref":"session","digest":"b"*64}
        with patch("trust_voice_school_call_invites.test_call_school",return_value=True), patch("trust_voice_school_call_invites.authorized_call_role",return_value=("admin",None)):
            self.cur.fetchone.side_effect=[grant,None,{"conflict":1}]
            with self.assertRaises(HTTPException) as err:
                refresh_fcm("school",uuid4(),body,"c"*64)
            self.assertEqual(err.exception.detail["error"],"fcm_refresh_conflict")
            self.assertFalse(any("INSERT INTO verifyd_school_call_devices" in c.args[0] for c in self.cur.execute.call_args_list))

    def test_rejected_initial_token_bootstraps_refresh_only_for_new_pilot_client(self):
        from trust_voice_school_call_delivery import enroll, CallDevice
        import json
        from uuid import uuid4
        self.modules["trust_voice_native_calls"]._auth.return_value=(None,{"session_id":"session"})
        self.modules["trust_voice_native_calls"]._token_cipher.return_value.encrypt.return_value=b"encrypted"
        with patch("trust_voice_school_call_invites.test_call_school",return_value=True), patch("trust_voice_school_call_invites.authorized_call_role",return_value=("admin",True)), patch.dict(os.environ,{"VERIFYD_NATIVE_CALL_TOKEN_ENCRYPTION_KEY":"test-only"}):
            self.cur.fetchone.side_effect=[{"invalid":1},None,None]
            response=enroll("school",uuid4(),CallDevice(transport="fcm",token="a"*48,background_refresh=True,client_build=23),"recipient","Bearer session",None)
            payload=json.loads(response.body)
            self.assertFalse(payload["registered"])
            self.assertTrue(payload["recovery_required"])
            self.assertRegex(payload["refresh_device"],r"^[0-9a-f]{64}$")
            self.assertNotIn("call_device",payload)
            self.assertFalse(any("INSERT INTO verifyd_school_call_devices" in c.args[0] for c in self.cur.execute.call_args_list))
            self.assertTrue(any("INSERT INTO verifyd_school_call_refresh_grants" in c.args[0] for c in self.cur.execute.call_args_list))
            self.cur.reset_mock()
            self.cur.fetchone.side_effect=[{"invalid":1}]
            with self.assertRaises(HTTPException) as err:
                enroll("school",uuid4(),CallDevice(transport="fcm",token="a"*48,background_refresh=True),"recipient","Bearer session",None)
            self.assertEqual(err.exception.status_code,409)
            self.assertFalse(any("INSERT INTO verifyd_school_call_refresh_grants" in c.args[0] for c in self.cur.execute.call_args_list))
