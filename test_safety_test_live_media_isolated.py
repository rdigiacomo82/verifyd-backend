"""Isolated policy and route tests; no real school data or media connections."""
import os
import sys
import types
import unittest
from unittest.mock import MagicMock, patch
from fastapi import HTTPException

# Load the real pilot module while isolating production database and identity adapters.
database=types.ModuleType("database")
database.get_db=MagicMock()
calls=types.ModuleType("trust_voice_school_call_invites")
def fail(status, code):
    raise HTTPException(status, detail={"error":code})
calls.fail=fail
calls.actor=MagicMock(return_value="synthetic-admin")
calls.authorized_call_role=MagicMock(return_value=("admin",False))
calls.test_call_school=lambda school: school=="synthetic-school"
broadcasts=types.ModuleType("trust_voice_school_broadcasts")
broadcasts.ROLE_SQL="SELECT identity_id, kind FROM fake_roles"
broadcasts.POLICY_VERSION="synthetic"
with patch.dict(sys.modules,{"database":database,
    "trust_voice_school_call_invites":calls,"trust_voice_school_broadcasts":broadcasts}):
    import trust_voice_school_test_live_media as pilot


class PilotPolicy(unittest.TestCase):
    def setUp(self):
        calls.actor.reset_mock()
        calls.authorized_call_role.reset_mock()
        calls.authorized_call_role.return_value=("admin",False)

    def test_disabled_by_default(self):
        with patch.dict(os.environ,{},clear=True):
            self.assertFalse(pilot.pilot_enabled("synthetic-school"))
            with self.assertRaises(HTTPException) as exc:
                pilot.prepare("synthetic-school","Bearer synthetic")
            self.assertEqual(exc.exception.status_code,404)
            calls.actor.assert_not_called()

    def test_explicit_allowlist(self):
        with patch.dict(os.environ,{"VERIFYD_SAFETY_TEST_LIVE_MEDIA_ENABLED":"1"},clear=True):
            self.assertTrue(pilot.pilot_enabled("synthetic-school"))
            self.assertFalse(pilot.pilot_enabled("another-school"))
            self.assertEqual(pilot.prepare("synthetic-school","Bearer synthetic"),"synthetic-admin")
            calls.actor.assert_called_once_with("synthetic-school","Bearer synthetic",None)

    def test_exact_synthetic_school(self):
        cur=MagicMock()
        cur.fetchone.return_value={"school_name":"Real School"}
        with self.assertRaises(HTTPException) as exc:
            pilot.authorize(cur,"synthetic-school","synthetic-admin")
        self.assertEqual(exc.exception.status_code,403)
        calls.authorized_call_role.assert_not_called()

    def test_nonadministrators_denied(self):
        cur=MagicMock()
        cur.fetchone.return_value={"school_name":"Test School"}
        for role in ("student","guardian","staff","response"):
            calls.authorized_call_role.return_value=(role,False)
            with self.subTest(role=role), self.assertRaises(HTTPException) as exc:
                pilot.authorize(cur,"synthetic-school","synthetic-id")
            self.assertEqual(exc.exception.status_code,403)

    def test_announcement_recipient_cannot_publish(self):
        rights=pilot.permissions("announcement",False)
        self.assertTrue(rights["can_subscribe"])
        self.assertFalse(rights["can_publish"])
        self.assertFalse(rights["can_publish_data"])
        self.assertEqual(rights["can_publish_sources"],[])

    def test_announcement_creator_audio_only(self):
        self.assertEqual(pilot.permissions("announcement",True)["can_publish_sources"],["microphone"])

    def test_room_camera_and_microphone_only(self):
        rights=pilot.permissions("response_room",False)
        self.assertEqual(rights["can_publish_sources"],["microphone","camera"])
        self.assertFalse(rights["can_publish_data"])

    def test_unknown_mode_denied(self):
        with self.assertRaises(HTTPException):
            pilot.permissions("unknown",True)

    def test_room_names_isolated(self):
        self.assertNotEqual(pilot.room_name("a","x"),pilot.room_name("b","x"))
        self.assertNotEqual(pilot.room_name("a","x"),pilot.room_name("a","y"))
        self.assertTrue(pilot.room_name("a","x").startswith("safety-test-live-"))

    def test_no_session_or_expired_session(self):
        cur=MagicMock()
        cur.fetchone.return_value=None
        with self.assertRaises(HTTPException) as exc:
            pilot.member_session(cur,"synthetic-school","fake-session","synthetic-id")
        self.assertEqual(exc.exception.status_code,404)
        self.assertIn("s.expires_at>clock_timestamp()",cur.execute.call_args.args[0])

    def test_worker_health_required(self):
        cur=MagicMock()
        cur.fetchone.return_value={"healthy":False}
        with self.assertRaises(HTTPException) as exc:
            pilot.require_worker(cur)
        self.assertEqual(exc.exception.status_code,503)
        cur.fetchone.return_value={"healthy":True}
        pilot.require_worker(cur)

    def test_revoked_persistent_session_cannot_receive_grant(self):
        cur=MagicMock()
        cur.fetchone.return_value=None
        with self.assertRaises(HTTPException) as exc:
            pilot.record_grant(cur,"synthetic-school","fake-room","synthetic-admin","revoked-session")
        self.assertEqual(exc.exception.status_code,403)
        self.assertEqual(cur.execute.call_count,1)

    def test_expiry_and_disable_close_room(self):
        row={"school_id":"synthetic-school","session_id":"fake-room","expired":True}
        cur=MagicMock()
        with patch.dict(os.environ,{"VERIFYD_SAFETY_TEST_LIVE_MEDIA_ENABLED":"1"},clear=True):
            self.assertTrue(pilot.invalid_room(cur,row))
        row["expired"]=False
        with patch.dict(os.environ,{},clear=True):
            self.assertTrue(pilot.invalid_room(cur,row))
        cur.execute.assert_not_called()

    def test_revoked_role_closes_room(self):
        row={"school_id":"synthetic-school","session_id":"fake-room","expired":False,
             "mode":"response_room","creator_id":"synthetic-admin"}
        cur=MagicMock()
        with patch.dict(os.environ,{"VERIFYD_SAFETY_TEST_LIVE_MEDIA_ENABLED":"1"},clear=True):
            with patch.object(pilot,"authorize",side_effect=HTTPException(403)):
                self.assertTrue(pilot.invalid_room(cur,row))

    def test_announcement_creator_must_remain_principal(self):
        row={"school_id":"synthetic-school","session_id":"fake-room","expired":False,
             "mode":"announcement","creator_id":"synthetic-admin"}
        with patch.dict(os.environ,{"VERIFYD_SAFETY_TEST_LIVE_MEDIA_ENABLED":"1"},clear=True):
            with patch.object(pilot,"authorize",return_value=False):
                self.assertTrue(pilot.invalid_room(MagicMock(),row))

    def test_revoked_grant_closes_room(self):
        row={"school_id":"synthetic-school","session_id":"fake-room","expired":False,
             "mode":"response_room","creator_id":"synthetic-admin"}
        cur=MagicMock()
        cur.fetchall.return_value=[{"identity_id":"synthetic-admin"}]
        cur.fetchone.return_value={"revoked":True}
        with patch.dict(os.environ,{"VERIFYD_SAFETY_TEST_LIVE_MEDIA_ENABLED":"1"},clear=True):
            with patch.object(pilot,"authorize",return_value=True):
                self.assertTrue(pilot.invalid_room(cur,row))
                self.assertIn("revoked_at IS NULL",cur.execute.call_args.args[0])
                cur.fetchone.return_value=None
                self.assertFalse(pilot.invalid_room(cur,row))

    def test_new_modes_default_off(self):
        with patch.dict(os.environ,{},clear=True):
            self.assertFalse(pilot.mode_enabled("radio"))
            self.assertFalse(pilot.mode_enabled("intercom"))
            self.assertTrue(pilot.mode_enabled("announcement"))
            self.assertTrue(pilot.mode_enabled("response_room"))
        with patch.dict(os.environ,{"VERIFYD_SAFETY_TEST_RADIO_ENABLED":"1"},clear=True):
            self.assertTrue(pilot.mode_enabled("radio"))
            self.assertFalse(pilot.mode_enabled("intercom"))

    def test_radio_initial_token_is_listen_only(self):
        for creator in (True,False):
            rights=pilot.permissions("radio",creator)
            self.assertFalse(rights["can_publish"])
            self.assertFalse(rights["can_publish_data"])
            self.assertEqual(rights["can_publish_sources"],[])

    def test_intercom_audio_only(self):
        self.assertEqual(pilot.permissions("intercom",True)["can_publish_sources"],["microphone"])

    def test_intercom_target_must_be_current_admin_and_unique(self):
        cur=MagicMock()
        cur.fetchone.side_effect=[{"registry":"present"},{"settings":{"assignments":[{"label":"Office","staff_id":"other"}]}}]
        self.assertEqual(pilot.intercom_recipients(cur,"school","caller","Office",{"caller","other"}),{"caller","other"})
        cur.fetchone.side_effect=[{"registry":"present"},{"settings":{"assignments":[{"label":"Office","staff_id":"other"}]}}]
        with self.assertRaises(HTTPException):
            pilot.intercom_recipients(cur,"school","caller","Office",{"caller"})

    def test_radio_uses_saved_admin_roster(self):
        cur=MagicMock()
        cur.fetchone.side_effect=[{"registry":"present"},{"settings":{"individuals":["other"],"groups":[]}}]
        self.assertEqual(pilot.radio_recipients(cur,"school","caller",{"caller","other"}),{"caller","other"})
        cur.fetchone.side_effect=[{"registry":"present"},{"settings":{"individuals":["student"],"groups":[]}}]
        with self.assertRaises(HTTPException):
            pilot.radio_recipients(cur,"school","caller",{"caller","other"})

    def test_abandoned_radio_lease_closes(self):
        with patch.dict(os.environ,{"VERIFYD_SAFETY_TEST_LIVE_MEDIA_ENABLED":"1","VERIFYD_SAFETY_TEST_RADIO_ENABLED":"1"},clear=True):
            self.assertTrue(pilot.invalid_room(MagicMock(),{"school_id":"synthetic-school","session_id":"room","expired":False,"mode":"radio","floor_owner":"admin","floor_expired":True}))

    def test_trip_duration_is_bounded_independently_of_other_modes(self):
        from datetime import timedelta
        self.assertEqual(pilot.trip_duration("trip"),timedelta(hours=12))
        for mode in ("announcement","radio","response_room","intercom"):
            self.assertEqual(pilot.trip_duration(mode),timedelta(minutes=15))

    def test_trip_readiness_requires_current_approved_roster(self):
        from datetime import datetime,timezone,timedelta
        now=datetime.now(timezone.utc)
        cur=MagicMock()
        cur.fetchall.return_value=[{"identity_id":"principal"},{"identity_id":"backup"}]
        with patch.object(pilot,"trip_roster",return_value=({"principal","backup"},{"child"},now+timedelta(hours=2))):
            state=pilot.trip_start_readiness(cur,"school","principal")
            self.assertTrue(state["ready"])
            self.assertEqual(state["adult_count"],2)
            self.assertEqual(state["student_count"],1)
        with patch.object(pilot,"trip_roster",side_effect=HTTPException(409,detail={"error":"trip_not_in_scheduled_window"})):
            self.assertEqual(pilot.trip_start_readiness(cur,"school","principal"),{"ready":False,"reason":"trip_not_in_scheduled_window"})
        with patch.object(pilot,"trip_roster",return_value=({str(i) for i in range(11)},{"child"},now)):
            self.assertFalse(pilot.trip_start_readiness(cur,"school","principal")["ready"])

    def test_trip_schedule_longer_than_day_limit_denied(self):
        from datetime import datetime,timezone,timedelta
        now=datetime.now(timezone.utc)
        cur=MagicMock()
        settings={"name":"Synthetic trip","departure":(now-timedelta(hours=1)).isoformat(),
                  "return_at":(now+timedelta(hours=12)).isoformat(),"staff_ids":["backup"],"student_ids":["child"]}
        cur.fetchone.side_effect=[{"registry":"present"},{"settings":settings},{"now":now}]
        with self.assertRaises(HTTPException):
            pilot.trip_roster(cur,"school","principal",{"principal","backup"})

    def test_trip_location_checkin_requires_finite_valid_coordinates(self):
        from pydantic import ValidationError
        self.assertEqual(pilot.TripLocationCheckIn(latitude=40.1,longitude=-73.2,accuracy_m=20).latitude,40.1)
        for change in ({"latitude":91},{"longitude":-181},{"accuracy_m":-1},{"latitude":float("nan")},{"longitude":float("inf")},{"student_id":"child"}):
            with self.assertRaises(ValidationError):
                pilot.TripLocationCheckIn(**{**{"latitude":40.1,"longitude":-73.2,"accuracy_m":20},**change})

    def test_trip_location_gate_and_existing_accepted_membership(self):
        cur=MagicMock()
        with patch.dict(os.environ,{},clear=True),patch.object(pilot,"attendance_scope") as attendance:
            with self.assertRaises(HTTPException):
                pilot.trip_location_scope(cur,"school","trip","adult","Bearer synthetic")
            attendance.assert_not_called()
        with patch.dict(os.environ,{"VERIFYD_SAFETY_TEST_TRIP_LOCATION_ENABLED":"1"},clear=True),patch.object(pilot,"attendance_scope",side_effect=HTTPException(403)):
            with self.assertRaises(HTTPException):
                pilot.trip_location_scope(cur,"school","trip","nonmember","Bearer synthetic")
        with patch.dict(os.environ,{"VERIFYD_SAFETY_TEST_TRIP_LOCATION_ENABLED":"1"},clear=True),patch.object(pilot,"attendance_scope"),patch.object(pilot,"session_ref",return_value="revoked"):
            cur.fetchone.return_value=None
            with self.assertRaises(HTTPException):
                pilot.trip_location_scope(cur,"school","trip","adult","Bearer synthetic")

    def test_trip_location_scope_requires_current_session_and_distinguishes_principal(self):
        cur=MagicMock()
        cur.fetchone.return_value={"exists":1}
        with patch.dict(os.environ,{"VERIFYD_SAFETY_TEST_TRIP_LOCATION_ENABLED":"1"},clear=True),patch.object(pilot,"attendance_scope") as attendance,patch.object(pilot,"session_ref",return_value="current"),patch.object(pilot,"authorize",return_value=False):
            self.assertEqual(pilot.trip_location_scope(cur,"school","trip","chaperone","Bearer synthetic"),("current",False))
            attendance.assert_called_once_with(cur,"school","trip","chaperone")
            self.assertEqual(cur.execute.call_args.args[1],("current","chaperone"))

    def test_trip_passive_grant_cannot_publish_or_accept_attendance(self):
        row={"mode":"trip","creator_id":"principal","acknowledged_at":None}
        self.assertEqual(pilot.trip_connection_rights(row,"chaperone",trip_listen_only=True),pilot.student_receive_permissions())
        self.assertIsNone(row["acknowledged_at"])
        self.assertTrue(pilot.trip_connection_rights(row,"chaperone")["can_publish"])
        for mode in ("announcement","radio","intercom","response_room"):
            with self.assertRaises(HTTPException):
                pilot.trip_connection_rights({**row,"mode":mode},"chaperone",trip_listen_only=True)
        with self.assertRaises(HTTPException):
            pilot.trip_connection_rights(row,"principal",trip_listen_only=True)
        with self.assertRaises(HTTPException):
            pilot.trip_connection_rights(row,"chaperone",listen_only=True,trip_listen_only=True)

    def test_trip_assignment_only_matches_saved_adult_id(self):
        cur=MagicMock()
        for identity,expected in (("assigned",True),("other",False),("child",False)):
            cur.fetchone.side_effect=[{"registry":"present"},{"settings":{"name":"Trip","staff_ids":["assigned"],"student_ids":["child"]}}]
            self.assertEqual(pilot.trip_assignment(cur,"school",identity),expected)
        cur.fetchone.side_effect=[{"registry":None}]
        self.assertFalse(pilot.trip_assignment(cur,"school","assigned"))

    def test_trip_staff_media_never_grants_camera(self):
        self.assertEqual(pilot.permissions("trip",True)["can_publish_sources"],["microphone"])
        self.assertFalse(pilot.mode_enabled("trip"))

    def test_trip_roster_separates_attendance_from_media(self):
        from datetime import datetime,timezone,timedelta
        now=datetime.now(timezone.utc)
        cur=MagicMock()
        settings={"name":"Synthetic trip","departure":(now-timedelta(minutes=1)).isoformat(),"return_at":(now+timedelta(minutes=5)).isoformat(),"staff_ids":["other"],"student_ids":["synthetic-child"]}
        cur.fetchone.side_effect=[{"registry":"present"},{"settings":settings},{"now":now}]
        cur.fetchall.return_value=[{"identity_id":"synthetic-child"}]
        staff,students,end=pilot.trip_roster(cur,"school","caller",{"caller","other"})
        self.assertEqual(staff,{"caller","other"})
        self.assertEqual(students,{"synthetic-child"})
        self.assertFalse(staff & students)
        cur.fetchone.side_effect=[{"registry":"present"},{"settings":{**settings,"staff_ids":["synthetic-child"]}},{"now":now}]
        with self.assertRaises(HTTPException):
            pilot.trip_roster(cur,"school","caller",{"caller","other"})

    def test_trip_outside_window_denied(self):
        from datetime import datetime,timezone,timedelta
        now=datetime.now(timezone.utc)
        cur=MagicMock()
        cur.fetchone.side_effect=[{"registry":"present"},{"settings":{"name":"Synthetic trip","departure":(now-timedelta(hours=2)).isoformat(),"return_at":(now-timedelta(hours=1)).isoformat()}},{"now":now}]
        with self.assertRaises(HTTPException):
            pilot.trip_roster(cur,"school","caller",{"caller"})

    def test_radio_renewal_bound_to_verified_lease_and_session(self):
        import uuid
        from contextlib import nullcontext
        sid,lease=uuid.uuid4(),uuid.uuid4()
        cur=MagicMock()
        conn=MagicMock()
        conn.cursor.return_value=cur
        row={"mode":"radio","floor_owner":"admin","floor_id":lease,
             "floor_session_ref":"trusted-session","floor_ready":True}
        cur.fetchone.return_value={"fresh":True}
        with patch.object(pilot,"prepare",return_value="admin"), \
             patch.object(pilot,"session_ref",return_value="trusted-session"), \
             patch.object(pilot,"get_db",side_effect=lambda:nullcontext(conn)), \
             patch.object(pilot,"authorize"),patch.object(pilot,"ensure"), \
             patch.object(pilot,"require_worker"),patch.object(pilot,"record_grant"), \
             patch.object(pilot,"member_session",return_value=row), \
             patch.object(pilot,"set_radio_floor") as provider:
            body=pilot.FloorRequest(lease_id=lease)
            result=pilot.radio_floor("school",sid,"renew",body,"Bearer synthetic")
            self.assertIn(b'"granted":true',result.body)
            self.assertIn(b'"lease_seconds":15',result.body)
            self.assertIn("LEAST(expires_at",cur.execute.call_args.args[0])
            # Repeat across multiple heartbeat periods without changing permissions.
            for _ in range(6):
                result=pilot.radio_floor("school",sid,"renew",body,"Bearer synthetic")
                self.assertEqual(result.status_code,200)
            provider.assert_not_called()
            for field,bad in (("floor_owner","other"),("floor_id",uuid.uuid4()),
                              ("floor_session_ref","other-device"),("floor_ready",False)):
                original=row[field];row[field]=bad
                with self.assertRaises(HTTPException) as exc:
                    pilot.radio_floor("school",sid,"renew",body,"Bearer synthetic")
                self.assertEqual(exc.exception.status_code,409)
                row[field]=original
            cur.fetchone.return_value={"fresh":False}
            with self.assertRaises(HTTPException) as exc:
                pilot.radio_floor("school",sid,"renew",body,"Bearer synthetic")
            self.assertEqual(exc.exception.status_code,409)
            provider.assert_not_called()

    def test_radio_speaker_status_is_not_a_publish_grant(self):
        from datetime import datetime,timezone,timedelta
        row={"session_id":"room","mode":"radio","written_instruction":"","expires_at":datetime.now(timezone.utc)+timedelta(minutes=1),
             "closed_at":None,"creator_id":"principal","floor_owner":"admin","floor_speaker":"ApprovedAdmin"}
        data=pilot.public(row,"principal")
        self.assertTrue(data["floor_held"])
        self.assertFalse(data["floor_is_mine"])
        self.assertEqual(data["floor_speaker"],"ApprovedAdmin")
        self.assertFalse(pilot.permissions("radio",False)["can_publish"])
        self.assertTrue(pilot.public(row,"admin")["floor_is_mine"])
        row["floor_owner"]=None
        self.assertIsNone(pilot.public(row,"admin")["floor_speaker"])

    def test_extended_intercom_role_scope_is_independent(self):
        cur=MagicMock()
        cur.fetchone.return_value={"school_name":"Test School"}
        env={"VERIFYD_SAFETY_TEST_INTERCOM_ENABLED":"1","VERIFYD_SAFETY_TEST_INTERCOM_ADULT_ROLES_ENABLED":"1"}
        with patch.dict(os.environ,env,clear=True):
            for role in ("staff","response"):
                with patch.object(pilot,"authorized_call_role",return_value=(role,False)):
                    self.assertEqual(pilot.authorize_media_member(cur,"school","adult","intercom"),(role,False))
                    for mode in ("radio","announcement","response_room","trip"):
                        with self.assertRaises(HTTPException) as exc:
                            pilot.authorize_media_member(cur,"school","adult",mode)
                        self.assertEqual(exc.exception.status_code,403)
            for role in ("student","guardian","district"):
                with patch.object(pilot,"authorized_call_role",return_value=(role,False)):
                    with self.assertRaises(HTTPException):
                        pilot.intercom_member_role(cur,"school","other")
            with patch.object(pilot,"authorized_call_role",return_value=("staff",False)):
                cur.fetchone.return_value={"school_name":"Different School"}
                with self.assertRaises(HTTPException):
                    pilot.intercom_member_role(cur,"school","adult")
        cur.fetchone.return_value={"school_name":"Test School"}
        with patch.dict(os.environ,{"VERIFYD_SAFETY_TEST_INTERCOM_ENABLED":"1"},clear=True),patch.object(pilot,"authorized_call_role",return_value=("staff",False)):
            with self.assertRaises(HTTPException):
                pilot.intercom_member_role(cur,"school","adult")

    def test_intercom_adult_roster_is_current_and_explicitly_gated(self):
        cur=MagicMock()
        cur.fetchall.return_value=[{"identity_id":"approved"}]
        with patch.dict(os.environ,{},clear=True):
            self.assertEqual(pilot.intercom_adults(cur,"school"),{"approved"})
            self.assertEqual(cur.execute.call_args.args[1][-1],["admin"])
        with patch.dict(os.environ,{"VERIFYD_SAFETY_TEST_INTERCOM_ENABLED":"1","VERIFYD_SAFETY_TEST_INTERCOM_ADULT_ROLES_ENABLED":"1"},clear=True):
            self.assertEqual(pilot.intercom_adults(cur,"school"),{"approved"})
            self.assertEqual(cur.execute.call_args.args[1][-1],["admin","staff","response"])

    def test_student_receive_rights_never_publish(self):
        self.assertEqual(pilot.student_receive_permissions(),{"can_subscribe":True,
            "can_publish":False,"can_publish_data":False,"can_publish_sources":[]})
        with patch.dict(os.environ,{},clear=True):
            self.assertFalse(pilot.student_intercom_enabled())
            with self.assertRaises(HTTPException):
                pilot.student_media_actor("synthetic-device")

    def test_student_restricted_actor_bound_to_school(self):
        import sys,types,hashlib
        fake=types.ModuleType("trust_voice_school_student_device")
        fake._session=MagicMock(return_value={"school_id":"synthetic-school","student_id":"child"})
        env={"VERIFYD_SAFETY_TEST_INTERCOM_ENABLED":"1",
             "VERIFYD_SAFETY_TEST_INTERCOM_STUDENT_RECEIVE_ENABLED":"1",
             "VERIFYD_SAFETY_TEST_LIVE_MEDIA_ENABLED":"1"}
        with patch.dict(os.environ,env,clear=True),patch.dict(sys.modules,{"trust_voice_school_student_device":fake}):
            school,child,digest=pilot.student_media_actor("synthetic-device")
            self.assertEqual((school,child),("synthetic-school","child"))
            self.assertEqual(digest,hashlib.sha256(b"synthetic-device").hexdigest())
            fake._session.return_value={"school_id":"different-school","student_id":"child"}
            with self.assertRaises(HTTPException):
                pilot.student_media_actor("synthetic-device")

    def test_student_bearer_cannot_use_adult_intercom_route(self):
        import uuid
        cur=MagicMock()
        cur.fetchone.return_value={"mode":"intercom","creator_id":"principal","session_id":str(uuid.uuid4())}
        with patch.object(pilot,"mode_enabled",return_value=True),patch.object(pilot,"authorize_media_member",side_effect=HTTPException(403)):
            with self.assertRaises(HTTPException):
                pilot.member_session(cur,"school",uuid.uuid4(),"child")
        cur.fetchone.return_value={"mode":"radio"}
        with patch.object(pilot,"mode_enabled",return_value=True):
            with self.assertRaises(HTTPException):
                pilot.member_session(cur,"school",uuid.uuid4(),"child",student_device=True)

    def test_student_target_revoked_or_not_eligible_never_added(self):
        cur=MagicMock()
        cur.fetchone.side_effect=[{"registry":"present"},{"settings":{"assignments":[{"label":"Room","staff_id":"child"}]}}]
        with patch.object(pilot,"intercom_adults",return_value={"principal"}),patch.object(pilot,"student_intercom_enabled",return_value=True),patch.object(pilot,"student_intercom_member",side_effect=HTTPException(403)):
            self.assertEqual(pilot.intercom_targets(cur,"school","Room"),{"principal"})

    def test_district_requires_named_verified_relationship(self):
        import sys,types
        cur=MagicMock()
        district=types.ModuleType("trust_voice_school_district_store")
        district.dashboard_schools=MagicMock(return_value=[])
        env={"VERIFYD_SAFETY_TEST_INTERCOM_ENABLED":"1",
             "VERIFYD_SAFETY_TEST_DISTRICT_MEDIA_ENABLED":"1",
             "VERIFYD_SAFETY_TEST_LIVE_MEDIA_ENABLED":"1"}
        with patch.dict(os.environ,{},clear=True):
            with self.assertRaises(HTTPException):
                pilot.district_contact(cur,"synthetic-school","district","contact")
        cur.fetchone.return_value={"school_name":"Test School"}
        with patch.dict(os.environ,env,clear=True),patch.dict(sys.modules,{"trust_voice_school_district_store":district}):
            with self.assertRaises(HTTPException) as exc:
                pilot.district_contact(cur,"synthetic-school","district","contact")
            self.assertEqual(exc.exception.status_code,403)
            district.dashboard_schools.assert_called_once_with(cur,"district","contact")
            district.dashboard_schools.return_value=["synthetic-school"]
            cur.fetchone.side_effect=[{"school_name":"Test School"},{"role":"superintendent","handle":"synthetic"}]
            self.assertEqual(pilot.district_contact(cur,"synthetic-school","district","contact")["role"],"superintendent")

    def test_district_readiness_requires_verified_contact_activation_and_transport(self):
        cur=MagicMock()
        with patch.object(pilot,"district_media_enabled",return_value=False):
            result=pilot.district_transport_readiness(cur,False,[])
            self.assertFalse(result["communications_available"])
            self.assertEqual(result["blockers"],["verified_school_link_required","verified_district_contact_required","district_media_disabled"])
            cur.execute.assert_not_called()
        media=types.ModuleType("trust_voice_group_video")
        media._configured=MagicMock(return_value=True)
        with patch.dict(sys.modules,{"trust_voice_group_video":media}),patch.object(pilot,"district_media_enabled",return_value=True),patch.object(pilot,"worker_ready",return_value=True) as worker:
            cur.fetchone.return_value={"registry":None}
            self.assertFalse(pilot.district_transport_readiness(cur,True,[{"identity_id":"contact"}])["communications_available"])
            worker.assert_not_called()
            cur.fetchone.return_value={"registry":"present"}
            self.assertTrue(pilot.district_transport_readiness(cur,True,[{"identity_id":"contact"}])["communications_available"])
            self.assertFalse(pilot.district_transport_readiness(cur,True,[])["communications_available"])
            worker.return_value=False
            self.assertIn("media_lifecycle_worker_unavailable",pilot.district_transport_readiness(cur,True,[{"identity_id":"contact"}])["blockers"])
            media._configured.return_value=False
            worker.return_value=True
            self.assertIn("school_call_media_unavailable",pilot.district_transport_readiness(cur,True,[{"identity_id":"contact"}])["blockers"])

    def test_reverse_district_call_requires_verified_leadership_and_principal(self):
        cur=MagicMock()
        with patch.object(pilot,"district_outgoing_enabled",return_value=False),patch.object(pilot,"district_contact") as contact:
            with self.assertRaises(HTTPException):
                pilot.district_pair(cur,"school","district","superintendent","principal",True)
            contact.assert_not_called()
        with patch.object(pilot,"district_outgoing_enabled",return_value=True),patch.object(pilot,"district_contact",return_value={"role":"superintendent"}) as contact,patch.object(pilot,"authorize",return_value=True) as principal:
            pilot.district_pair(cur,"school","district","superintendent","principal",True)
            contact.assert_called_once_with(cur,"school","district","superintendent")
            principal.assert_called_once_with(cur,"school","principal")
            principal.return_value=False
            with self.assertRaises(HTTPException):
                pilot.district_pair(cur,"school","district","superintendent","other",True)
            principal.return_value=True
            contact.return_value={"role":"communications"}
            with self.assertRaises(HTTPException):
                pilot.district_pair(cur,"school","district","staff","principal",True)
            contact.side_effect=HTTPException(403)
            with self.assertRaises(HTTPException):
                pilot.district_pair(cur,"school","district","revoked","principal",True)

    def test_district_answer_is_recipient_specific(self):
        cur=MagicMock()
        for answer in (None,{"acknowledged_at":None}):
            cur.fetchone.return_value=answer
            self.assertIsNone(pilot.district_recipient_answer(cur,"school","session","contact"))
        cur.fetchone.return_value={"acknowledged_at":"accepted"}
        self.assertEqual(pilot.district_recipient_answer(cur,"school","session","contact"),"accepted")
        self.assertEqual(cur.execute.call_args.args[1],("school","session","contact"))
        for creator in (True,False):
            rights=pilot.permissions("intercom",creator)
            self.assertEqual(rights["can_publish_sources"],["microphone"])
            self.assertFalse(rights["can_publish_data"])

    def test_district_retry_revalidates_session_and_reports_recipient_answer(self):
        import uuid,json
        cur=MagicMock()
        sid=uuid.uuid4()
        current={"session_id":sid,"district_id":"district","district_recipient_id":"contact",
                 "creator_id":"principal","expires_at":"future","acknowledged_at":None}
        cur.fetchone.return_value=current
        media=types.ModuleType("trust_voice_group_video")
        media._configured=lambda:True
        body=pilot.DistrictCallRequest(client_id=uuid.uuid4(),district_id="district",recipient_id="contact")
        with patch.dict(sys.modules,{"trust_voice_group_video":media}),patch.object(pilot,"get_db") as db,patch.object(pilot,"district_media_actor",return_value=("principal","ref")),patch.object(pilot,"ensure"),patch.object(pilot,"require_worker"),patch.object(pilot,"authorize",return_value=True),patch.object(pilot,"district_contact"),patch.object(pilot,"district_session",return_value=current) as session,patch.object(pilot,"record_grant") as grant,patch.object(pilot,"district_recipient_answer",return_value="accepted"):
            db.return_value.__enter__.return_value.cursor.return_value=cur
            result=json.loads(pilot.district_media_start("school",body,"Bearer synthetic").body)
            self.assertFalse(result["created"])
            self.assertTrue(result["session"]["answered"])
            session.assert_called_once_with(cur,"school",sid,"principal")
            grant.assert_called_once_with(cur,"school",sid,"principal","ref")
            session.side_effect=HTTPException(404)
            with self.assertRaises(HTTPException):
                pilot.district_media_start("school",body,"Bearer synthetic")

    def test_district_session_is_not_ordinary_school_intercom(self):
        import uuid
        cur=MagicMock()
        cur.fetchone.return_value={"mode":"intercom","district_id":"district","creator_id":"principal"}
        with patch.object(pilot,"mode_enabled",return_value=True):
            for device in (False,True):
                with self.assertRaises(HTTPException) as exc:
                    pilot.member_session(cur,"school",uuid.uuid4(),"other",student_device=device)
                self.assertEqual(exc.exception.status_code,404)

    def test_district_room_closes_on_relationship_revocation(self):
        import uuid
        cur=MagicMock()
        row={"mode":"intercom","school_id":"synthetic-school","session_id":uuid.uuid4(),
             "creator_id":"principal","district_id":"district","district_recipient_id":"contact","expired":False}
        cur.fetchall.return_value=[{"identity_id":"principal"},{"identity_id":"contact"}]
        with patch.object(pilot,"pilot_enabled",return_value=True),patch.object(pilot,"mode_enabled",return_value=True),\
             patch.object(pilot,"authorize",return_value=True),patch.object(pilot,"district_media_enabled",return_value=True),\
             patch.object(pilot,"district_contact",side_effect=HTTPException(403)):
            self.assertTrue(pilot.invalid_room(cur,row))

    def test_intercom_auto_listen_is_receive_only_and_not_an_answer(self):
        row={"mode":"intercom","creator_id":"principal","acknowledged_at":None}
        rights=pilot.intercom_connection_rights(row,"recipient",True)
        self.assertTrue(rights["can_subscribe"])
        self.assertFalse(rights["can_publish"])
        self.assertFalse(rights["can_publish_data"])
        self.assertEqual(rights["can_publish_sources"],[])
        self.assertIsNone(row["acknowledged_at"])
        self.assertTrue(pilot.intercom_connection_rights(row,"principal",False)["can_publish"])
        for mode in ("announcement","radio","response_room","trip"):
            with self.assertRaises(HTTPException):
                pilot.intercom_connection_rights({**row,"mode":mode},"recipient",True)
        with self.assertRaises(HTTPException):
            pilot.intercom_connection_rights(row,"principal",True)

    def test_native_listener_is_independently_gated(self):
        import importlib
        with patch.dict(sys.modules,{"database":database,"trust_voice_school_test_live_media":pilot}):
            native=importlib.import_module("trust_voice_school_native_media")
        cur=MagicMock()
        with patch.dict(os.environ,{},clear=True):
            with self.assertRaises(HTTPException):
                native.device(cur,"synthetic-school","a"*64)
            cur.execute.assert_not_called()
        with patch.dict(os.environ,{"VERIFYD_SAFETY_TEST_NATIVE_MEDIA_ENABLED":"1","VERIFYD_SAFETY_TEST_LIVE_MEDIA_ENABLED":"1"},clear=True):
            with self.assertRaises(HTTPException):
                native.device(cur,"another-school","a"*64)
            cur.execute.assert_not_called()
            cur.fetchone.return_value=None
            with self.assertRaises(HTTPException):
                native.device(cur,"synthetic-school","a"*64)
            self.assertIn("NOT d.student",cur.execute.call_args.args[0])
            self.assertIn("v.revoked_at IS NULL",cur.execute.call_args.args[0])
            self.assertNotIn("a"*64,str(cur.execute.call_args.args[1]))

    def test_native_listener_cannot_join_other_modes_or_create_microphone(self):
        import importlib
        with patch.dict(sys.modules,{"database":database,"trust_voice_school_test_live_media":pilot}):
            native=importlib.import_module("trust_voice_school_native_media")
        cur=MagicMock()
        for mode in ("response_room","trip","unknown"):
            with patch.object(pilot,"member_session",return_value={"mode":mode,"creator_id":"principal"}):
                with self.assertRaises(HTTPException):
                    native.scoped_session(cur,"school","room","listener")
        for row in ({"mode":"intercom","creator_id":"listener"},{"mode":"announcement","creator_id":"listener"},
                    {"mode":"intercom","creator_id":"principal","district_id":"other-district"}):
            with patch.object(pilot,"member_session",return_value=row):
                with self.assertRaises(HTTPException):
                    native.scoped_session(cur,"school","room","listener")
        with patch.object(pilot,"member_session",return_value={"mode":"radio","creator_id":"principal"}),patch.object(pilot,"invalid_room",return_value=False):
            self.assertEqual(native.scoped_session(cur,"school","room","listener")["mode"],"radio")
        self.assertFalse(pilot.student_receive_permissions()["can_publish"])

    def test_native_media_alert_is_not_voip_or_critical(self):
        from safety_notification_policy import native_payloads
        apns,fcm=native_payloads("school_media","synthetic",30,123)
        self.assertEqual(apns["aps"]["interruption-level"],"active")
        self.assertEqual(fcm["priority"],"NORMAL")
        self.assertEqual(fcm["data"]["type"],"routine")
        self.assertNotIn("school",fcm["data"])
        self.assertNotIn("session_id",fcm["data"])

    def test_ptt_requires_explicit_gate_and_current_radio_floor(self):
        import importlib
        with patch.dict(sys.modules,{"database":database,"trust_voice_school_test_live_media":pilot}):
            native=importlib.import_module("trust_voice_school_native_media")
        with patch.dict(os.environ,{},clear=True):
            self.assertFalse(native.ptt_enabled("synthetic-school"))
        env={"VERIFYD_SAFETY_TEST_LIVE_MEDIA_ENABLED":"1","VERIFYD_SAFETY_TEST_RADIO_ENABLED":"1",
             "VERIFYD_SAFETY_TEST_NATIVE_MEDIA_ENABLED":"1","VERIFYD_SAFETY_TEST_IOS_PTT_ENABLED":"1"}
        with patch.dict(os.environ,env,clear=True):
            self.assertTrue(native.ptt_enabled("synthetic-school"))
            self.assertFalse(native.ptt_enabled("other-school"))
        row={"mode":"radio","floor_owner":"sender","floor_id":"lease","floor_ready":True,"floor_expired":False}
        with patch.object(pilot,"member_session",return_value=row):
            self.assertEqual(native.ptt_floor(MagicMock(),"school","room","listener","lease"),row)
            for who,lease in (("sender","lease"),("listener","stale")):
                with self.assertRaises(HTTPException):
                    native.ptt_floor(MagicMock(),"school","room",who,lease)
        for change in ({"floor_ready":False},{"floor_expired":True},{"mode":"intercom"},{"district_id":"district"}):
            with patch.object(pilot,"member_session",return_value={**row,**change}):
                with self.assertRaises(HTTPException):
                    native.ptt_floor(MagicMock(),"school","room","listener","lease")
        self.assertFalse(pilot.student_receive_permissions()["can_publish"])

    def test_request_rejects_radio_and_empty_instruction(self):
        import uuid
        from pydantic import ValidationError
        for mode in ("announcement","intercom","unknown"):
            with self.subTest(mode=mode), self.assertRaises(ValidationError):
                pilot.PilotRequest(mode=mode,client_id=uuid.uuid4())


if __name__=="__main__":
    unittest.main()
