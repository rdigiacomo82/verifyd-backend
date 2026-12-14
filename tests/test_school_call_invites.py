import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from fastapi import HTTPException
from pydantic import ValidationError
from trust_voice_school_call_invites import CallRequest, check_participants, native_call_enabled, test_call_school


class SchoolCalls(unittest.TestCase):
    def test_only_call_media_and_response_rooms_are_valid(self):
        args = dict(request_id=uuid4(), recipient_id='user')
        self.assertIsNone(CallRequest(media='audio',**args).response_room_id)
        for extra in [dict(media='alert'),dict(media='video',response_room_id='other')]:
            with self.assertRaises(ValidationError):
                CallRequest(**args, **extra)

    def test_participant_roles_and_room_membership(self):
        caller, callee, blocked = Mock(return_value=('admin',True)), Mock(return_value=('admin',False)), Mock(return_value=False)
        self.enterContext(patch.dict('sys.modules',{
            'trust_voice_school_broadcasts': Mock(role=callee),
            'trust_voice_blocking': Mock(identities_blocked=blocked),
        }))
        self.enterContext(patch("trust_voice_school_call_invites.authorized_call_role",caller))
        self.enterContext(patch("trust_voice_school_call_invites.enabled",return_value=True))
        cur=Mock()
        check_participants(cur,'school','principal','delegate',None)
        for kind in ('student','guardian','staff','response','unknown'):
            for first,second in (('admin',kind),(kind,'admin'),('student','guardian'),('guardian','student')):
                with self.subTest(first=first,second=second):
                    caller.return_value=(first,False)
                    callee.return_value=(second,False)
                    for room in (None,'room'):
                        with self.assertRaises(HTTPException):
                            check_participants(cur,'school','a','b',room)
        caller.return_value=('admin',True);callee.return_value=('admin',False)
        for row in (None,{'audience':'guardians'}):
            cur.fetchone.return_value=row
            with self.assertRaises(HTTPException):
                check_participants(cur,'school','a','b','room')
        for audience in ('administrators','response'):
            cur.fetchone.return_value={'audience':audience}
            check_participants(cur,'school','a','b','room')
        with self.assertRaises(HTTPException):
            check_participants(cur,'school','a','a',None)
        blocked.return_value=True
        with self.assertRaises(HTTPException):
            check_participants(cur,'school','a','b',None)

    def test_current_school_roles_keep_native_device_registration(self):
        from trust_voice_school_call_invites import authorized_call_role
        cur=Mock()
        cur.fetchone.return_value={"active":True}
        role=Mock()
        with patch.dict("sys.modules",{"trust_voice_school_broadcasts":Mock(role=role)}):
            for kind in ("student","guardian","staff","response","admin"):
                role.return_value=(kind,False)
                self.assertEqual(authorized_call_role(cur,"school","identity"),(kind,False))
            role.side_effect=HTTPException(403)
            with self.assertRaises(HTTPException):
                authorized_call_role(cur,"school","revoked")

    def test_inactive_school_cannot_enable_calling(self):
        from trust_voice_school_call_invites import authorized_call_role
        cur=Mock()
        cur.fetchone.return_value={"active":False}
        with patch.dict("sys.modules",{"trust_voice_school_broadcasts":Mock()}):
            with self.assertRaises(HTTPException):
                authorized_call_role(cur,"school","user")

    def test_explicit_test_school_scope_does_not_enable_other_schools(self):
        with patch.dict("os.environ",{"VERIFYD_SAFETY_NATIVE_CALLS_ENABLED":"0",
                                      "VERIFYD_SAFETY_TEST_CALL_SCHOOL_IDS":"synthetic"},clear=False):
            self.assertTrue(native_call_enabled("synthetic"))
            self.assertTrue(test_call_school("synthetic"))
            self.assertFalse(native_call_enabled("another"))
            self.assertFalse(native_call_enabled(""))
        with patch.dict("os.environ",{"VERIFYD_SAFETY_NATIVE_CALLS_ENABLED":"0",
                                      "VERIFYD_SAFETY_TEST_CALL_SCHOOL_IDS":""},clear=False):
            self.assertFalse(native_call_enabled("synthetic"))

    def test_inactive_school_pilot_requires_exact_id_name_and_current_membership(self):
        from trust_voice_school_call_invites import authorized_call_role
        cur=Mock()
        role=Mock(return_value=("admin",True))
        with patch.dict("os.environ",{"VERIFYD_SAFETY_TEST_CALL_SCHOOL_IDS":"synthetic"},clear=False), \
             patch.dict("sys.modules",{"trust_voice_school_broadcasts":Mock(role=role)}):
            cur.fetchone.side_effect=[{"active":False}]
            with self.assertRaises(HTTPException):
                authorized_call_role(cur,"another","principal")
            role.assert_not_called()
            cur.fetchone.side_effect=[{"active":False},{"school_name":"Actual School"}]
            with self.assertRaises(HTTPException):
                authorized_call_role(cur,"synthetic","principal")
            role.assert_not_called()
            cur.fetchone.side_effect=[{"active":False},{"school_name":"Test School"}]
            self.assertEqual(authorized_call_role(cur,"synthetic","principal"),("admin",True))
            role.side_effect=HTTPException(403)
            cur.fetchone.side_effect=[{"active":False},{"school_name":"Test School"}]
            with self.assertRaises(HTTPException):
                authorized_call_role(cur,"synthetic","revoked")

    def test_test_pilot_has_no_response_room_bypass(self):
        with patch.dict("os.environ",{"VERIFYD_SAFETY_TEST_CALL_SCHOOL_IDS":"synthetic"},clear=False), \
             patch.dict("sys.modules",{
                 "trust_voice_school_broadcasts":Mock(role=Mock(return_value=("admin",False))),
                 "trust_voice_blocking":Mock(identities_blocked=Mock(return_value=False))}), \
             patch("trust_voice_school_call_invites.authorized_call_role",return_value=("admin",True)):
            cur=Mock()
            check_participants(cur,"synthetic","principal","admin",None)
            with self.assertRaises(HTTPException) as err:
                check_participants(cur,"synthetic","principal","admin","room")
            self.assertEqual(err.exception.detail["error"],"test_school_direct_calls_only")
            cur.execute.assert_not_called()

    def test_incoming_discovery_requires_current_admin_and_filters_blocked_calls(self):
        import json
        from datetime import datetime, timezone
        from trust_voice_school_call_invites import incoming_calls
        cur = Mock()
        db = Mock()
        db.__enter__ = Mock(return_value=Mock(cursor=Mock(return_value=cur)))
        db.__exit__ = Mock(return_value=False)
        base = dict(media="audio", response_room_id=None, state="ringing",
                    expires_at=datetime.now(timezone.utc), recipient="delegate")
        allowed = dict(base, id=uuid4(), caller="principal")
        blocked = dict(base, id=uuid4(), caller="revoked")
        with patch.dict("sys.modules", {"database": Mock(get_db=Mock(return_value=db))}), \
             patch("trust_voice_school_call_invites.authorized_call_role") as role, \
             patch("trust_voice_school_call_invites.check_participants") as participants:
            for kind in ("student", "guardian", "staff", "response"):
                role.return_value = (kind, False)
                with self.assertRaises(HTTPException) as exc:
                    incoming_calls("school", "delegate")
                self.assertEqual(exc.exception.status_code, 403)
            cur.execute.assert_not_called()
            role.return_value = ("admin", False)
            cur.fetchone.return_value = {"registry": None}
            self.assertEqual(json.loads(incoming_calls("school", "delegate").body)["invitations"], [])
            cur.fetchone.return_value = {"registry": "verifyd_school_call_invites"}
            cur.fetchall.return_value = [allowed, blocked]
            participants.side_effect = [None, HTTPException(403)]
            response = incoming_calls("school", "delegate")
            result = json.loads(response.body)
            self.assertEqual([item["id"] for item in result["invitations"]], [str(allowed["id"])])
            self.assertNotIn("caller", result["invitations"][0])
            self.assertEqual(response.headers["cache-control"], "no-store")
            self.assertEqual(cur.execute.call_args.args[1], ("school", "delegate"))
            self.assertIn("recipient=%s", cur.execute.call_args.args[0])
            self.assertIn("expires_at>clock_timestamp()", cur.execute.call_args.args[0])

    def test_foreground_test_requires_exact_allowlist_and_synthetic_name(self):
        from trust_voice_school_call_invites import foreground_test_allowed
        cur=Mock()
        with patch.dict("os.environ",{"VERIFYD_SAFETY_TEST_CALL_SCHOOL_IDS":"synthetic"}):
            self.assertFalse(foreground_test_allowed(cur,"other"))
            cur.execute.assert_not_called()
            cur.fetchone.return_value={"school_name":"Actual School"}
            self.assertFalse(foreground_test_allowed(cur,"synthetic"))
            cur.fetchone.return_value={"school_name":"Test School"}
            self.assertTrue(foreground_test_allowed(cur,"synthetic"))
