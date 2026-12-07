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
        caller, callee, blocked = Mock(), Mock(), Mock(return_value=False)
        modules = {
            'trust_voice_school_broadcasts': Mock(COMMAND_ROLES={'admin','response'},role=callee),
            'trust_voice_school_live_comms': Mock(authorized=caller),
            'trust_voice_blocking': Mock(identities_blocked=blocked),
        }
        self.enterContext(patch.dict('sys.modules',modules))
        self.enterContext(patch("trust_voice_school_call_invites.authorized_call_role",caller))
        self.enterContext(patch("trust_voice_school_call_invites.enabled",return_value=True))
        cur = Mock()
        caller.return_value = ('admin', True)
        for kind in ('student','unknown'):
            callee.return_value = (kind,False)
            with self.assertRaises(HTTPException):
                check_participants(cur,'school','a','b',None)
        for kind in ('guardian','staff'):
            callee.return_value = (kind,False)
            check_participants(cur,'school','a','b',None)
        callee.return_value = ('response',False)
        check_participants(cur,'school','a','b',None)
        for row in (None,{'audience':'administrators'}):
            cur.fetchone.return_value = row
            with self.assertRaises(HTTPException):
                check_participants(cur,'school','a','b','room')
        cur.fetchone.return_value = {'audience':'response'}
        check_participants(cur,'school','a','b','room')
        blocked.return_value = True
        with self.assertRaises(HTTPException):
            check_participants(cur,'school','a','b',None)

    def test_student_can_call_only_a_currently_routed_guardian(self):
        cur, verified = Mock(), Mock()
        roles = Mock(COMMAND_ROLES={'admin','response'}, role=Mock(return_value=('guardian',False)))
        modules = {
            'trust_voice_school_broadcasts': roles,
            'trust_voice_school_live_comms': Mock(authorized=Mock(return_value=('student',False))),
            'trust_voice_blocking': Mock(identities_blocked=Mock(return_value=False)),
            'trust_voice_school_safety_training': Mock(_verified_training_contact=verified),
        }
        with patch.dict('sys.modules',modules), patch('trust_voice_school_call_invites.authorized_call_role',return_value=('student',False)):
            cur.fetchone.return_value = None
            with self.assertRaises(HTTPException):
                check_participants(cur,'school','child','adult',None)
            cur.fetchone.return_value = {'approved':1}
            check_participants(cur,'school','child','adult',None)
            verified.assert_called_with(cur,'school','child','adult')

    def test_inactive_school_cannot_enable_calling(self):
        from trust_voice_school_call_invites import authorized_call_role
        cur=Mock()
        cur.fetchone.return_value={"active":False}
        with patch.dict("sys.modules",{"trust_voice_school_broadcasts":Mock()}):
            with self.assertRaises(HTTPException):
                authorized_call_role(cur,"school","user")
