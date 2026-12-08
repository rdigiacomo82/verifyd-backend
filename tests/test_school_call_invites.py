import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from fastapi import HTTPException
from pydantic import ValidationError
from trust_voice_school_call_invites import CallRequest, check_participants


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

    def test_only_current_administrator_may_enroll_native_call_device(self):
        from trust_voice_school_call_invites import authorized_call_role
        cur=Mock()
        cur.fetchone.return_value={"active":True}
        role=Mock()
        with patch.dict("sys.modules",{"trust_voice_school_broadcasts":Mock(role=role)}):
            for kind in ("student","guardian","staff","response"):
                role.return_value=(kind,False)
                with self.assertRaises(HTTPException):
                    authorized_call_role(cur,"school","identity")
            role.return_value=("admin",False)
            self.assertEqual(authorized_call_role(cur,"school","identity"),("admin",False))

    def test_inactive_school_cannot_enable_calling(self):
        from trust_voice_school_call_invites import authorized_call_role
        cur=Mock()
        cur.fetchone.return_value={"active":False}
        with patch.dict("sys.modules",{"trust_voice_school_broadcasts":Mock()}):
            with self.assertRaises(HTTPException):
                authorized_call_role(cur,"school","user")
