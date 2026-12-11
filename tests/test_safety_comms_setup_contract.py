"""Run only against the disposable CI PostgreSQL database.

Exercise real setup and district grant SQL with synthetic identities. The
existing authentication/consent resolver is stubbed here; production SSO,
notification delivery, and full application staging require separate tests.
"""
import importlib.util
import os
from pathlib import Path
import sys
import types
import unittest
import uuid
from contextlib import contextmanager
from unittest.mock import patch
from fastapi import HTTPException
import psycopg2
from psycopg2.extras import RealDictCursor

ROOT=Path(__file__).resolve().parents[1]
URL=os.environ.get("SAFETY_COMMS_TEST_DATABASE_URL","")

class SetupContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not URL:
            raise unittest.SkipTest("requires disposable PostgreSQL database")
        cls.namespace="test_comms_"+uuid.uuid4().hex
        with psycopg2.connect(URL) as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE SCHEMA "+cls.namespace)
        @contextmanager
        def db():
            conn=psycopg2.connect(URL,cursor_factory=RealDictCursor,options="-c search_path="+cls.namespace)
            try:
                with conn:
                    yield conn
            finally:
                conn.close()
        cls.db=staticmethod(db)
        with db() as conn:
            cur=conn.cursor()
            cur.execute("""CREATE TABLE verifyd_identities(id TEXT PRIMARY KEY,handle TEXT,handle_lower TEXT,
                email_lower TEXT,status TEXT,email_verified BOOLEAN);
                CREATE TABLE verifyd_safety_training_schools(school_id TEXT PRIMARY KEY);
                CREATE TABLE verifyd_safety_training_members(school_id TEXT,identity_id TEXT,role TEXT,kind TEXT);
                INSERT INTO verifyd_safety_training_schools VALUES('school_a'),('school_b');
                INSERT INTO verifyd_identities VALUES
                    ('p','principal','principal','p@example.invalid','active',TRUE),
                    ('q','otherprincipal','otherprincipal','q@example.invalid','active',TRUE),
                    ('r','responder','responder','r@example.invalid','active',TRUE),
                    ('s','student','student','s@example.invalid','supervised_child',FALSE),
                    ('d','district','district','d@example.invalid','active',TRUE),
                    ('e','otherdistrict','otherdistrict','e@example.invalid','active',TRUE),
                    ('owner','owner','owner','owner@example.invalid','active',TRUE);
                INSERT INTO verifyd_safety_training_members VALUES
                    ('school_a','p','principal','admin'),('school_a','r','responder','response'),
                    ('school_a','s','student','student'),('school_b','q','principal','admin');""")
        def actor(token):
            return {"id":token,"email_verified":token!="unverified"}
        def admin(cur,sid,aid):
            if (sid,aid) not in {("school_a","p"),("school_b","q")}:
                raise HTTPException(403)
            return "principal"
        modules={
            "database":types.SimpleNamespace(get_db=db),
            "trust_voice_school_safety_training":types.SimpleNamespace(_actor=actor),
            "trust_voice_school_safety_registration":types.SimpleNamespace(_school_admin=admin),
            "trust_voice_school_broadcasts":types.SimpleNamespace(
                schema=lambda:None,POLICY_VERSION="synthetic",
                ROLE_SQL="SELECT identity_id,kind FROM verifyd_safety_training_members WHERE %s::text IS NOT NULL AND %s::text IS NOT NULL AND school_id=%s"),
        }
        def load(name):
            spec=importlib.util.spec_from_file_location(name,ROOT/(name+".py"))
            mod=importlib.util.module_from_spec(spec)
            with patch.dict(sys.modules,{**modules,name:mod}):
                spec.loader.exec_module(mod)
            return mod
        cls.setup=load("trust_voice_school_comms_setup")
        cls.district=load("trust_voice_school_district_store")
        cls.env=patch.dict(os.environ,{"VERIFYD_SAFETY_COMMS_SETUP_ENABLED":"true",
            "VERIFYD_SAFETY_COMMS_SETUP_SCHOOL_IDS":"school_a,school_b"})
        cls.env.start()

    @classmethod
    def tearDownClass(cls):
        cls.env.stop()
        with psycopg2.connect(URL) as conn:
            with conn.cursor() as cur:
                cur.execute("DROP SCHEMA "+cls.namespace+" CASCADE")

    def test_default_off_and_scope(self):
        with patch.dict(os.environ,{"VERIFYD_SAFETY_COMMS_SETUP_ENABLED":"false"}):
            with self.assertRaises(HTTPException) as e:
                self.setup.get_setup("school_a","p")
            self.assertEqual(e.exception.status_code,404)
        for token in ("r","q","unverified"):
            with self.assertRaises(HTTPException) as e:
                self.setup.get_setup("school_a",token)
            self.assertEqual(e.exception.status_code,403)

    def test_save_roster_revision_channels(self):
        api=self.setup
        result=api.save_setup("school_a","school","direct",api.Save(revision=0,settings={"favorites":["r"]}),"p")
        self.assertEqual(result["config"]["revision"],1)
        self.assertFalse(result["operational_ready"])
        self.assertEqual(api.get_setup("school_a","p")["configs"][0]["settings"]["favorites"],["r"])
        self.assertEqual(api.get_setup("school_b","q")["configs"],[])
        for settings in ({"favorites":["q"]},{"favorites":["s"]},{"favorites":["r"],"backups":["r"]}):
            with self.assertRaises(HTTPException) as e:
                api.save_setup("school_a","school","direct",api.Save(revision=1,settings=settings),"p")
            self.assertEqual(e.exception.status_code,422)
        with self.assertRaises(HTTPException) as e:
            api.save_setup("school_a","school","direct",api.Save(revision=0,settings={}),"p")
        self.assertEqual(e.exception.status_code,409)
        api.save_setup("school_a","emergency","direct",api.Save(revision=0,settings={"backups":["r"]}),"p")
        self.assertEqual(len(api.get_setup("school_a","p")["configs"]),2)
        with self.db() as conn:
            conn.cursor().execute("DELETE FROM verifyd_safety_training_members WHERE identity_id='r'")
        self.assertTrue(all(c["needs_review"] for c in api.get_setup("school_a","p")["configs"]))

    def test_emergency_ack_and_trip_roster(self):
        api=self.setup
        people=[{"identity_id":"s","role":"student"},{"identity_id":"r","role":"response"}]
        with self.assertRaises(ValueError):
            api.validate("announcement","emergency",{"acknowledgment_required":False},people)
        with self.assertRaises(ValueError):
            api.validate("trip","school",{"student_ids":["r"]},people)
        with self.assertRaises(ValueError):
            api.validate("room","school",{"participants":["r"],"coordinator":"s"},people)
        self.assertEqual(api.validate("trip","school",{"student_ids":["s"],"staff_ids":["r"]},people)["student_ids"],["s"])

    def test_district_individual_grant_revocation(self):
        self.district.ensure_schema()
        with self.db() as conn:
            cur=conn.cursor()
            cur.execute("""INSERT INTO verifyd_safety_districts(district_id,display_name,verified_at,verified_by)
                VALUES('district','Synthetic',NOW(),'owner');
                INSERT INTO verifyd_safety_district_members(district_id,identity_id,role,verified_at,verified_by,accepted_at)
                VALUES('district','d','superintendent',NOW(),'owner',NOW()),
                      ('district','e','deputy',NOW(),'owner',NOW());
                INSERT INTO verifyd_safety_district_school_links(school_id,district_id,proposed_by,school_accepted_at,
                    district_accepted_at,verified_at,verified_by,dashboard_allowed)
                VALUES('school_a','district','p',NOW(),NOW(),NOW(),'owner',TRUE)""")
            self.assertEqual(self.district.dashboard_schools(cur,"district","d"),[])
            cur.execute("""INSERT INTO verifyd_safety_district_invitations(invitation_id,school_id,invited_by,full_name,email,role,
                recipient_id,district_id,accepted_at,approved_at,approved_by)
                VALUES('inv','school_a','p','Synthetic','d@example.invalid','superintendent','d','district',NOW(),NOW(),'p')""")
            self.assertEqual(self.district.dashboard_schools(cur,"district","d"),["school_a"])
            self.assertEqual(self.district.dashboard_schools(cur,"district","e"),[])
            cur.execute("UPDATE verifyd_safety_district_invitations SET revoked_at=NOW() WHERE invitation_id='inv'")
            self.assertEqual(self.district.dashboard_schools(cur,"district","d"),[])


class DistrictOnboardingContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not URL:
            raise unittest.SkipTest("requires disposable PostgreSQL database")
        cls.namespace="test_district_onboard_"+uuid.uuid4().hex
        with psycopg2.connect(URL) as conn:
            conn.cursor().execute("CREATE SCHEMA "+cls.namespace)
        @contextmanager
        def db():
            conn=psycopg2.connect(URL,cursor_factory=RealDictCursor,options="-c search_path="+cls.namespace)
            try:
                with conn:
                    yield conn
            finally:
                conn.close()
        cls.db=staticmethod(db)
        with db() as conn:
            cur=conn.cursor()
            cur.execute("""CREATE TABLE verifyd_identities(id TEXT PRIMARY KEY,handle TEXT,handle_lower TEXT,
                email_lower TEXT,status TEXT,email_verified BOOLEAN);
                CREATE TABLE verifyd_safety_training_schools(school_id TEXT PRIMARY KEY,school_name TEXT);
                CREATE TABLE verifyd_safety_training_members(school_id TEXT,identity_id TEXT,role TEXT);
                INSERT INTO verifyd_safety_training_schools VALUES('school_a','Fictional School');
                INSERT INTO verifyd_identities VALUES
                    ('p','principal','principal','p@example.invalid','active',TRUE),
                    ('d','district','district','d@example.invalid','active',TRUE),
                    ('e','existing','existing','e@example.invalid','active',TRUE),
                    ('owner','owner','owner','owner@example.invalid','active',TRUE);
                INSERT INTO verifyd_safety_training_members(school_id,identity_id,role) VALUES('school_a','p','principal');""")
        def load(name,modules):
            spec=importlib.util.spec_from_file_location(name,ROOT/(name+".py"))
            mod=importlib.util.module_from_spec(spec)
            with patch.dict(sys.modules,{**modules,name:mod}):
                spec.loader.exec_module(mod)
            return mod
        modules={"database":types.SimpleNamespace(get_db=db,is_valid_email=lambda email:"@" in email)}
        cls.store=load("trust_voice_school_district_store",modules)
        cls.store.ensure_schema()
        def prepare(token):
            with db() as conn:
                cur=conn.cursor()
                cur.execute("SELECT * FROM verifyd_identities WHERE id=%s AND status='active' AND email_verified",(token,))
                row=cur.fetchone()
                if not row:
                    raise HTTPException(403)
                return dict(row)
        def admin(cur,sid,aid):
            return "principal" if (sid,aid)==("school_a","p") else "other"
        def operator(actor):
            if actor["id"]!="owner":
                raise HTTPException(403)
        cls.registration=load("trust_voice_school_district_registration",{
            **modules,"trust_voice_school_safety_training":types.SimpleNamespace(_actor=prepare,_operator=operator),
            "trust_voice_school_safety_consents":types.SimpleNamespace(_consent_schema=lambda:None),
            "trust_voice_school_district_store":cls.store,
            "trust_voice_school_district_dashboard":types.SimpleNamespace(dashboard_enabled=lambda:True)})
        cls.dashboard=load("trust_voice_school_district_dashboard",{
            **modules,"trust_voice_school_safety_training":types.SimpleNamespace(_actor=prepare),
            "trust_voice_school_safety_consents":types.SimpleNamespace(_consent_schema=lambda:None,_school_accepted=lambda cur,sid:sid=="school_a"),
            "trust_voice_school_district_store":cls.store,
            "trust_voice_school_comms_extensions_policy":types.SimpleNamespace(enabled=lambda sid,tool:sid=="school_a")})
        cls.registration.prepare("p")
        cls.api=load("trust_voice_school_district_invitations",{
            **modules,"trust_voice_school_district_registration":cls.registration,
            "trust_voice_school_safety_training":types.SimpleNamespace(_operator=operator),
            "trust_voice_school_safety_registration":types.SimpleNamespace(_school_admin=admin),
            "trust_voice_school_comms_extensions_policy":types.SimpleNamespace(enabled=lambda sid,tool:sid=="school_a")})
        cls.env=patch.dict(os.environ,{"VERIFYD_SAFETY_DISTRICT_INVITATIONS_ENABLED":"1","RESEND_API_KEY":""})
        cls.env.start()
        with db() as conn:
            cur=conn.cursor()
            cur.execute("""INSERT INTO verifyd_safety_districts(district_id,display_name,verified_at,verified_by)
                VALUES('district','Fictional District',NOW(),'owner');
                INSERT INTO verifyd_safety_district_school_links(school_id,district_id,proposed_by,
                school_accepted_at,district_accepted_at,verified_at,verified_by,dashboard_allowed)
                VALUES('school_a','district','p',NOW(),NOW(),NOW(),'owner',TRUE)""")

    @classmethod
    def tearDownClass(cls):
        cls.env.stop()
        with psycopg2.connect(URL) as conn:
            conn.cursor().execute("DROP SCHEMA "+cls.namespace+" CASCADE")

    def setUp(self):
        # Each test must start from the same synthetic district and school.
        # This connection is bound to the randomly named disposable CI schema
        # created by setUpClass; never use production tables for cleanup.
        with self.db() as conn:
            cur=conn.cursor()
            cur.execute("SELECT current_schema() AS name")
            if cur.fetchone()["name"]!=self.namespace:
                raise RuntimeError("unexpected test schema")
            cur.execute("SELECT to_regclass('verifyd_safety_district_member_requests') AS present")
            if cur.fetchone()["present"]:
                cur.execute("DELETE FROM verifyd_safety_district_member_requests")
            cur.execute("SELECT to_regclass('verifyd_safety_district_team_invites') AS present")
            if cur.fetchone()["present"]:
                cur.execute("DELETE FROM verifyd_safety_district_team_invites")
            cur.execute("DELETE FROM verifyd_safety_district_application_recoveries")
            cur.execute("DELETE FROM verifyd_safety_district_applications")
            cur.execute("DELETE FROM verifyd_safety_district_invitations")
            cur.execute("DELETE FROM verifyd_safety_district_members")

    def test_superintendent_manages_own_district_team_without_school_grants(self):
        api=self.api
        with self.db() as conn:
            conn.cursor().execute("""INSERT INTO verifyd_safety_district_members
                (district_id,identity_id,role,verified_at,verified_by,accepted_at)
                VALUES('district','d','superintendent',NOW(),'owner',NOW())""")
        payload=api.TeamInvite(full_name="Synthetic Deputy",email="e@example.invalid",role="deputy")
        confirm=api.TeamConfirm(confirmed=True)
        with patch.object(api,"send_invitation_email",return_value=("provider_accepted",None)) as sender:
            for wrong in ("p","e","owner"):
                with self.assertRaises(HTTPException):
                    api.invite_team("district",payload,wrong)
            with self.assertRaises(HTTPException):
                api.invite_team("other_district",payload,"d")
            iid=api.invite_team("district",payload,"d")["invitation_id"]
            sender.assert_called_once_with(iid,"e@example.invalid")
            with self.assertRaises(HTTPException):
                api.invite_team("district",payload,"d")
            self.assertEqual(api.my_team_invites("p")["invitations"],[])
            self.assertEqual(api.my_team_invites("e")["invitations"][0]["invitation_id"],iid)
            with self.assertRaises(HTTPException):
                api.approve_team("district",iid,confirm,"d")
            with self.assertRaises(HTTPException):
                api.accept_team(iid,confirm,"p")
            with patch.dict(sys.modules,{"trust_voice_school_district_dashboard":types.SimpleNamespace(dashboard_enabled=lambda:True)}):
                email,row=api.onboarding_invitation(api.InviteCode(invitation_id=iid,email="e@example.invalid"))
                self.assertEqual(email,"e@example.invalid")
                self.assertEqual(row["role"],"deputy")
            self.assertTrue(api.accept_team(iid,confirm,"e")["accepted"])
            for wrong in ("p","e","owner"):
                with self.assertRaises(HTTPException):
                    api.approve_team("district",iid,confirm,wrong)
            self.assertFalse(api.approve_team("district",iid,confirm,"d")["school_access_granted"])
            self.assertTrue(api.approve_team("district",iid,confirm,"d")["approved"])
            self.assertIsNotNone(api.team_invites("district","d")["invitations"][0]["approved_at"])
            with self.db() as conn:
                cur=conn.cursor()
                self.assertEqual(self.store.dashboard_schools(cur,"district","e"),[])
                cur.execute("SELECT role,verified_by,accepted_at FROM verifyd_safety_district_members WHERE district_id='district' AND identity_id='e'")
                member=cur.fetchone()
                self.assertEqual(member["role"],"deputy")
                self.assertEqual(member["verified_by"],"d")
                self.assertIsNotNone(member["accepted_at"])
            media=types.SimpleNamespace(pilot_enabled=lambda sid:False,district_outgoing_enabled=lambda:False,
                authorize=lambda cur,sid,identity:False,district_transport_readiness=lambda *args:{})
            with patch.dict(os.environ,{"VERIFYD_SAFETY_LIVE_COMMS_ENABLED":"1","VERIFYD_SAFETY_DISTRICT_CONNECT_ENABLED":"1"}),patch.dict(sys.modules,{"trust_voice_school_test_live_media":media}):
                team=self.dashboard.district_dashboard("d")["districts"][0]["team"]
                self.assertIn({"handle":"existing","role":"deputy","is_self":False,"authorized_school_count":0},team)
            self.assertTrue(api.revoke_team("district",iid,confirm,"d")["revoked"])
            self.assertEqual(api.my_team_invites("e")["invitations"],[])
            with self.db() as conn:
                cur=conn.cursor()
                cur.execute("SELECT revoked_at FROM verifyd_safety_district_members WHERE district_id='district' AND identity_id='e'")
                self.assertIsNotNone(cur.fetchone()["revoked_at"])

    def test_district_distress_atomic_selection_and_delivery_scope(self):
        from fastapi import BackgroundTasks
        from unittest.mock import MagicMock
        api=self.api
        name="trust_voice_school_broadcasts"
        spec=importlib.util.spec_from_file_location(name,ROOT/(name+".py"))
        alerts=importlib.util.module_from_spec(spec)
        fake_push=MagicMock(return_value={"sent":1})
        def auth(token):
            with self.db() as conn:
                cur=conn.cursor()
                cur.execute("SELECT * FROM verifyd_identities WHERE id=%s AND status='active' AND email_verified",(token,))
                row=cur.fetchone()
                if not row:
                    raise HTTPException(403)
                return dict(row)
        stubs={"database":types.SimpleNamespace(get_db=self.db),
            "trust_voice_school_safety_training":types.SimpleNamespace(_actor=auth,_audit=lambda *args:None),
            "trust_voice_school_safety_consents":types.SimpleNamespace(_school_accepted=lambda cur,sid:True,POLICY_VERSION="synthetic"),
            "trust_voice_school_principal_alerts":types.SimpleNamespace(_schema=lambda:None,_auto_ready=lambda cur,sid:True,_readiness=lambda cur,sid:{}),
            "trust_voice_push":types.SimpleNamespace(notify_identity_push=fake_push),
            "trust_voice_school_district_store":self.store,
            "trust_voice_school_district_dashboard":types.SimpleNamespace(dashboard_enabled=lambda:True),
            "trust_voice_school_comms_extensions_policy":types.SimpleNamespace(enabled=lambda sid,tool:sid in {"school_a","school_b"})}
        with patch.dict(sys.modules,{**stubs,name:alerts}):
            spec.loader.exec_module(alerts)
            alerts.schema()
            with self.db() as conn:
                cur=conn.cursor()
                cur.execute("""INSERT INTO verifyd_safety_district_members
                    (district_id,identity_id,role,verified_at,verified_by,accepted_at)
                    VALUES('district','e','deputy',NOW(),'owner',NOW())""")
                cur.execute("UPDATE verifyd_safety_training_schools SET school_name='Test School' WHERE school_id='school_a'")
                cur.execute("INSERT INTO verifyd_safety_training_schools VALUES('school_b','Test School')")
                cur.execute("INSERT INTO verifyd_safety_training_members(school_id,identity_id,role) VALUES('school_b','p','principal')")
                cur.execute("""INSERT INTO verifyd_safety_district_school_links
                    (school_id,district_id,proposed_by,school_accepted_at,district_accepted_at,verified_at,verified_by,dashboard_allowed)
                    VALUES('school_b','district','p',NOW(),NOW(),NOW(),'owner',TRUE)""")
            iid=api.invite("school_a",api.Invite(full_name="Authorized Deputy",
                email="e@example.invalid",role="deputy"),"p")["invitation_id"]
            api.accept_invite(iid,api.Acceptance(district_id="district"),"e")
            api.approve("school_a",iid,"p")
            with self.db() as conn:
                conn.cursor().execute("""INSERT INTO verifyd_safety_district_invitations
                    (invitation_id,school_id,invited_by,full_name,email,handle_lower,role,
                    recipient_id,district_id,accepted_at,approved_at,approved_by)
                    VALUES('synthetic_second_invite','school_b','p','Synthetic Deputy','e@example.invalid','existing','deputy',
                    'e','district',NOW(),NOW(),'p')""")
            flags={"VERIFYD_SAFETY_SCHOOL_BROADCASTS_ENABLED":"1",
                "VERIFYD_SAFETY_TEST_DISTRICT_BROADCASTS_ENABLED":"1",
                "VERIFYD_SAFETY_TEST_DISTRICT_BROADCAST_SCHOOL_IDS":"school_a,school_b"}
            body=alerts.DistrictSend(client_id=uuid.uuid4(),school_ids=["school_a","school_b"],
                all_schools=True,audience="staff",category="other",instructions="Synthetic drill only",
                hold_confirmed=True,confirmed_test_scope=True)
            try:
                with patch.dict(os.environ,flags),patch.object(alerts,"gate",return_value=True),patch.object(alerts,"roster",return_value=[{"identity_id":"p","kind":"admin"}]):
                    with patch.dict(os.environ,{"VERIFYD_SAFETY_TEST_DISTRICT_BROADCASTS_ENABLED":"0"}):
                        self.assertFalse(alerts.district_broadcast_read("district","e")["send_enabled"])
                        with self.assertRaises(HTTPException):
                            alerts.district_broadcast_send("district",body,BackgroundTasks(),"e")
                    self.assertTrue(alerts.district_broadcast_read("district","e")["send_enabled"])
                    for wrong in ("p","d","owner"):
                        with self.assertRaises(HTTPException):
                            alerts.district_broadcast_send("district",body,BackgroundTasks(),wrong)
                    for selection in (["school_a"],["school_a","foreign"]):
                        with self.assertRaises(HTTPException):
                            alerts.district_broadcast_send("district",body.model_copy(update={"school_ids":selection}),BackgroundTasks(),"e")
                    with patch.dict(os.environ,{"VERIFYD_SAFETY_TEST_DISTRICT_BROADCAST_SCHOOL_IDS":"school_a"}):
                        with self.assertRaises(HTTPException):
                            alerts.district_broadcast_send("district",body,BackgroundTasks(),"e")
                    self.assertEqual(alerts.district_broadcast_read("district","e")["alerts"],[])
                    with self.assertRaises(HTTPException):
                        alerts.district_broadcast_send("district",body.model_copy(update={"audience":"everyone"}),BackgroundTasks(),"e")
                    tasks=BackgroundTasks()
                    result=alerts.district_broadcast_send("district",body,tasks,"e")
                    self.assertEqual(len(result["alerts"]),2)
                    self.assertEqual(len(tasks.tasks),2)
                    self.assertFalse(result["device_delivery_confirmed"])
                    self.assertTrue(alerts.district_broadcast_send("district",body,BackgroundTasks(),"e")["duplicate"])
                    with self.assertRaises(HTTPException):
                        alerts.district_broadcast_send("district",body.model_copy(update={"instructions":"Different"}),BackgroundTasks(),"e")
                    status=alerts.district_broadcast_read("district","e")
                    self.assertEqual(len(status["alerts"]),2)
                    self.assertEqual([x["active_broadcasts"] for x in status["schools"]],[1,1])
                    self.assertTrue(all(x["test_only"] for x in status["schools"]))
                    job={"alert_id":result["alerts"][0]["alert_id"],"school_id":"school_a","sender_id":"e",
                         "recipient_id":"p","role_kind":"admin","audience":"staff","category":"other",
                         "class_label":None,"grade_label":None,"parent_alert_id":None,"district_origin_id":"district"}
                    with patch.object(alerts,"role",return_value=("admin",True)) as role:
                        self.assertEqual(alerts._deliver(job),1)
                        role.assert_called_once_with(unittest.mock.ANY,"school_a","p")
                        fake_push.assert_called_once()
                        self.assertEqual(fake_push.call_args.kwargs["title"],"VeriFYD Safety — DISTRICT DRILL")
                        self.assertIn("District drill.",fake_push.call_args.kwargs["body"])
                        # The isolated district fixture previously exercised sending only.
                        # Include the production read path's coordinator dependencies.
                        with self.db() as conn:
                            cur=conn.cursor()
                            cur.execute("ALTER TABLE verifyd_safety_training_members ADD COLUMN IF NOT EXISTS response_accepted_at TIMESTAMPTZ")
                            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_safety_school_admin_delegations
                                (school_id TEXT,identity_id TEXT,accepted_at TIMESTAMPTZ,revoked_at TIMESTAMPTZ)""")
                        with patch.object(alerts,"readiness_details",return_value={}),patch.object(alerts,"acknowledged",return_value=False),patch.object(alerts,"extensions_enabled",return_value=False):
                            records=alerts.read_for("school_a","p")["alerts"]
                        receipt=next(x for x in records if x["alert_id"]==job["alert_id"])
                        self.assertEqual(receipt["instructions"],"DISTRICT DRILL - Synthetic drill only")
                        self.assertTrue(all(x["can_close"] for x in status["alerts"]))
                        confirm=alerts.DistrictClose(confirmed=True,hold_confirmed=True,closure_reason="  Controlled drill complete  ")
                        from pydantic import ValidationError
                        for value in ("","x"*401):
                            with self.assertRaises(ValidationError):
                                alerts.DistrictClose(confirmed=True,hold_confirmed=True,closure_reason=value)
                        with self.assertRaises(ValidationError):
                            alerts.DistrictClose(confirmed=True,hold_confirmed=True)
                        with self.assertRaises(HTTPException):
                            alerts.district_broadcast_close("district",job["alert_id"],confirm.model_copy(update={"closure_reason":"   "}),"e")
                        other=result["alerts"][1]["alert_id"]
                        for wrong in ("p","d","owner"):
                            with self.assertRaises(HTTPException):
                                alerts.district_broadcast_close("district",other,confirm,wrong)
                        with self.assertRaises(HTTPException):
                            alerts.district_broadcast_close("foreign",other,confirm,"e")
                        with self.assertRaises(HTTPException):
                            alerts.district_broadcast_close("district","unrelated",confirm,"e")
                        with patch.dict(os.environ,{"VERIFYD_SAFETY_TEST_DISTRICT_BROADCASTS_ENABLED":"0"}):
                            closed=alerts.district_broadcast_close("district",other,confirm,"e")
                            self.assertTrue(closed["closed"])
                            self.assertFalse(closed["all_clear_broadcast"])
                            self.assertEqual(closed["closure_reason"],"Controlled drill complete")
                            with self.assertRaises(HTTPException):
                                alerts.district_broadcast_close("district",other,confirm.model_copy(update={"closure_reason":"Changed reason"}),"e")
                            self.assertEqual(alerts.district_broadcast_close("district",other,confirm,"e")["closed_at"],closed["closed_at"])
                        after=alerts.district_broadcast_read("district","e")
                        self.assertEqual(sum(x["active_broadcasts"] for x in after["schools"]),1)
                        self.assertFalse(next(x for x in after["alerts"] if x["alert_id"]==other)["can_close"])
                        self.assertEqual(next(x for x in after["alerts"] if x["alert_id"]==other)["closure_reason"],"Controlled drill complete")
                        self.assertIsNone(next(x for x in after["alerts"] if x["alert_id"]==job["alert_id"])["closure_reason"])
                        self.assertEqual(len(after["alerts"]),2)
                        self.assertEqual(alerts._deliver({**job,"alert_id":other,"school_id":"school_b"}),0)
                        self.assertEqual(fake_push.call_count,1)
                        api.revoke("school_a",iid,"p")
                        with self.assertRaises(HTTPException):
                            alerts.district_broadcast_close("district",job["alert_id"],confirm,"e")
                        self.assertEqual(alerts._deliver(job),0)
                        self.assertEqual(fake_push.call_count,1)
            finally:
                with self.db() as conn:
                    cur=conn.cursor()
                    cur.execute("DELETE FROM verifyd_safety_broadcast_recipients")
                    cur.execute("DELETE FROM verifyd_safety_broadcasts")
                    cur.execute("DELETE FROM verifyd_safety_district_invitations WHERE school_id='school_b'")
                    cur.execute("DELETE FROM verifyd_safety_district_school_links WHERE school_id='school_b'")
                    cur.execute("DELETE FROM verifyd_safety_training_members WHERE school_id='school_b'")
                    cur.execute("DELETE FROM verifyd_safety_training_schools WHERE school_id='school_b'")
                    cur.execute("UPDATE verifyd_safety_training_schools SET school_name='Fictional School' WHERE school_id='school_a'")

    def test_district_dashboard_directory_and_readiness_are_scoped(self):
        api=self.api
        with self.db() as conn:
            cur=conn.cursor()
            cur.execute("""INSERT INTO verifyd_safety_district_members
                (district_id,identity_id,role,verified_at,verified_by,accepted_at)
                VALUES('district','e','deputy',NOW(),'owner',NOW()),
                      ('district','d','superintendent',NOW(),'owner',NOW())""")
        iid=api.invite("school_a",api.Invite(full_name="Authorized Deputy",
            email="e@example.invalid",role="deputy"),"p")["invitation_id"]
        api.accept_invite(iid,api.Acceptance(district_id="district"),"e")
        api.approve("school_a",iid,"p")
        fake_media=types.SimpleNamespace(pilot_enabled=lambda sid:True,district_outgoing_enabled=lambda:True,
            authorize=lambda cur,sid,identity:identity=="p",district_transport_readiness=lambda cur,linked,eligible:{"communications_available":True,"blockers":[]})
        with patch.dict(os.environ,{"VERIFYD_SAFETY_LIVE_COMMS_ENABLED":"1","VERIFYD_SAFETY_DISTRICT_CONNECT_ENABLED":"1"}),patch.dict(sys.modules,{"trust_voice_school_test_live_media":fake_media}):
            response=self.dashboard.district_dashboard("e")
            district=response["districts"][0]
            self.assertEqual(len(district["schools"]),1)
            self.assertEqual(district["team"],[{"handle":"existing","role":"deputy","is_self":True,"authorized_school_count":1}])
            self.assertTrue(response["readiness_available"])
            self.assertFalse(response["incident_status_available"])
            self.assertFalse(response["communications_available"]) # fictional name is not exact Test School
            self.assertEqual(self.dashboard.district_dashboard("p")["districts"],[])
            self.assertEqual(self.dashboard.district_dashboard("d")["districts"][0]["schools"],[])
            self.assertNotIn("existing",[x["handle"] for x in self.dashboard.district_dashboard("d")["districts"][0]["team"]])
            with self.db() as conn:
                conn.cursor().execute("UPDATE verifyd_safety_training_schools SET school_name='Test School' WHERE school_id='school_a'")
            try:
                self.assertTrue(self.dashboard.district_dashboard("e")["communications_available"])
                self.assertEqual(self.dashboard.district_dashboard("e")["districts"][0]["schools"][0]["principal_contacts"],[{"identity_id":"p","handle":"principal","role":"principal","district_id":"district"}])
                api.revoke("school_a",iid,"p")
                self.assertFalse(self.dashboard.district_dashboard("e")["communications_available"])
                self.assertEqual(self.dashboard.district_dashboard("e")["districts"][0]["schools"],[])
            finally:
                with self.db() as conn:
                    conn.cursor().execute("UPDATE verifyd_safety_training_schools SET school_name='Fictional School' WHERE school_id='school_a'")

    def test_original_principal_can_request_own_application_correction(self):
        api,reg=self.api,self.registration
        legacy=reg.apply(reg.Application(display_name="Principal Entry",office_email="e@example.invalid",
            office_phone="5555550100",authority_reference="Synthetic authority only"),"p")["application_id"]
        iid=api.invite("school_a",api.Invite(full_name="Invited Superintendent",
            email="e@example.invalid",role="superintendent"),"p")["invitation_id"]
        proposal=reg.RecoveryProposal(invitation_id=iid,correction_verified=True)
        with patch.dict(sys.modules,{"trust_voice_school_district_invitations":api}):
            self.assertEqual(reg.mine("p")["applications"][0]["own_recovery_candidates"],[])
            with self.assertRaises(HTTPException):
                reg.request_own_recovery(legacy,proposal,"p")
            api.preapprove("school_a",iid,"p")
            self.assertEqual(reg.mine("p")["applications"][0]["own_recovery_candidates"][0]["invitation_id"],iid)
            self.assertEqual(reg.mine("d")["applications"],[])
            for unauthorized in ("d","e","owner"):
                with self.assertRaises(HTTPException):
                    reg.request_own_recovery(legacy,proposal,unauthorized)
            rid=reg.request_own_recovery(legacy,proposal,"p")["recovery_id"]
            self.assertEqual(reg.request_own_recovery(legacy,proposal,"p")["recovery_id"],rid)
            self.assertEqual(reg.mine("p")["applications"][0]["own_recovery_candidates"][0]["recovery_id"],rid)
            self.assertEqual(api.my_invites("e")["invitations"][0]["recovery_id"],rid)
            with self.assertRaises(HTTPException):
                api.confirm_application_recovery(rid,api.RecoveryConfirmation(confirm_connection=True),"p")
            req=api.confirm_application_recovery(rid,api.RecoveryConfirmation(confirm_connection=True),"e")
            self.assertFalse(req["school_access_granted"])
            self.assertEqual(reg.mine("p")["applications"][0]["status"],"rejected")
            self.assertEqual(reg.mine("e")["applications"][0]["display_name"],"Principal Entry")
            with self.assertRaises(HTTPException):
                reg.review(req["application_id"],reg.Decision(decision="approve",authority_verified=True,school_agreement_verified=True),"p")
            with self.db() as conn:
                self.assertEqual(self.store.dashboard_schools(conn.cursor(),"district","e"),[])

    def test_recover_mismatched_application_without_reentering_details(self):
        api,reg=self.api,self.registration
        legacy=reg.apply(reg.Application(display_name="Recovered District",office_email="e@example.invalid",
            office_phone="5555550100",authority_reference="Synthetic authority only"),"d")["application_id"]
        iid=api.invite("school_a",api.Invite(full_name="New Superintendent",
            email="e@example.invalid",role="superintendent"),"p")["invitation_id"]
        api.preapprove("school_a",iid,"p")
        self.assertTrue(api.my_invites("e")["invitations"][0]["prior_application_needs_review"])
        self.assertIsNone(api.my_invites("e")["invitations"][0]["recovery_id"])
        proposal=reg.RecoveryProposal(invitation_id=iid,correction_verified=True)
        with patch.dict(sys.modules,{"trust_voice_school_district_invitations":api}):
            with self.assertRaises(HTTPException):
                reg.propose_recovery(legacy,proposal,"p")
            rid=reg.propose_recovery(legacy,proposal,"owner")["recovery_id"]
            self.assertEqual(reg.propose_recovery(legacy,proposal,"owner")["recovery_id"],rid)
            with self.assertRaises(HTTPException):
                reg.review(legacy,reg.Decision(decision="approve",authority_verified=True),"owner")
            self.assertEqual(api.my_invites("e")["invitations"][0]["recovery_id"],rid)
            self.assertEqual(api.my_invites("d")["invitations"],[])
            with self.assertRaises(HTTPException):
                api.confirm_application_recovery(rid,api.RecoveryConfirmation(confirm_connection=True),"d")
            req=api.confirm_application_recovery(rid,api.RecoveryConfirmation(confirm_connection=True),"e")
            self.assertFalse(req["school_access_granted"])
            self.assertEqual(api.confirm_application_recovery(rid,api.RecoveryConfirmation(confirm_connection=True),"e")["application_id"],req["application_id"])
            self.assertEqual(reg.mine("d")["applications"][0]["status"],"rejected")
            self.assertEqual(reg.mine("e")["applications"][0]["display_name"],"Recovered District")
            self.assertEqual(api.my_invites("e")["invitations"][0]["connection_application_status"],"pending")
            with self.db() as conn:
                cur=conn.cursor()
                self.assertEqual(self.store.dashboard_schools(cur,"district","e"),[])
                cur.execute("SELECT conditional_approved_at,accepted_at,approved_at FROM verifyd_safety_district_invitations WHERE invitation_id=%s",(iid,))
                row=cur.fetchone()
                self.assertIsNotNone(row["conditional_approved_at"])
                self.assertIsNone(row["accepted_at"])
                self.assertIsNone(row["approved_at"])
                cur.execute("DELETE FROM verifyd_safety_district_school_links WHERE school_id='school_a'")
            did=None
            try:
                result=reg.review(req["application_id"],reg.Decision(decision="approve",authority_verified=True,school_agreement_verified=True),"owner")
                did=result["district_id"]
                self.assertTrue(result["school_access_granted"])
                self.assertFalse(result["media_authorized"])
                with self.db() as conn:
                    cur=conn.cursor()
                    self.assertEqual(self.store.dashboard_schools(cur,did,"e"),["school_a"])
                    self.assertEqual(self.store.dashboard_schools(cur,did,"d"),[])
            finally:
                with self.db() as conn:
                    cur=conn.cursor()
                    cur.execute("DELETE FROM verifyd_safety_district_application_recoveries WHERE recovery_id=%s",(rid,))
                    if did:
                        cur.execute("DELETE FROM verifyd_safety_district_applications WHERE district_id=%s",(did,))
                        cur.execute("DELETE FROM verifyd_safety_district_invitations WHERE district_id=%s",(did,))
                        cur.execute("DELETE FROM verifyd_safety_district_school_links WHERE district_id=%s",(did,))
                        cur.execute("DELETE FROM verifyd_safety_district_members WHERE district_id=%s",(did,))
                        cur.execute("DELETE FROM verifyd_safety_districts WHERE district_id=%s",(did,))
                    cur.execute("""INSERT INTO verifyd_safety_district_school_links
                        (school_id,district_id,proposed_by,school_accepted_at,district_accepted_at,
                        verified_at,verified_by,dashboard_allowed)
                        VALUES('school_a','district','p',NOW(),NOW(),NOW(),'owner',TRUE)
                        ON CONFLICT(school_id) DO NOTHING""")

    def test_single_superintendent_request_and_independent_combined_review(self):
        api,reg=self.api,self.registration
        # Old mismatched applicant is not silently reassigned.
        legacy=reg.apply(reg.Application(display_name="Legacy District",office_email="e@example.invalid",
            office_phone="5555550100",authority_reference="Synthetic authority only"),"d")["application_id"]
        iid=api.invite("school_a",api.Invite(full_name="New Superintendent",
            email="e@example.invalid",role="superintendent"),"p")["invitation_id"]
        body=api.ConnectionRequest(display_name="New District",office_email="e@example.invalid",
            office_phone="5555550100",authority_reference="Synthetic authority only",confirm_connection=True)
        with self.assertRaises(HTTPException):
            api.request_connection(iid,body,"d")
        req=api.request_connection(iid,body,"e")
        self.assertFalse(req["school_access_granted"])
        self.assertEqual(api.request_connection(iid,body,"e")["application_id"],req["application_id"])
        self.assertEqual(api.my_invites("e")["invitations"][0]["connection_application_status"],"pending")
        self.assertEqual(api.school_invites("school_a","p")["invitations"][0]["connection_application_status"],"pending")
        self.assertEqual(reg.mine("d")["applications"][0]["application_id"],legacy)
        decision=reg.Decision(decision="approve",authority_verified=True,school_agreement_verified=True)
        with patch.dict(sys.modules,{"trust_voice_school_district_invitations":api}):
            with self.assertRaises(HTTPException):
                reg.review(legacy,decision,"owner")
            with self.assertRaises(HTTPException):
                reg.review(req["application_id"],decision,"owner")
            api.preapprove("school_a",iid,"p")
            with self.assertRaises(HTTPException):
                reg.review(req["application_id"],reg.Decision(decision="approve",authority_verified=True),"owner")
            with self.assertRaises(HTTPException):
                reg.review(req["application_id"],decision,"p")
            with self.db() as conn:
                conn.cursor().execute("DELETE FROM verifyd_safety_district_school_links WHERE school_id='school_a'")
            did=None
            try:
                reg.review(legacy,reg.Decision(decision="reject"),"owner")
                result=reg.review(req["application_id"],decision,"owner")
                did=result["district_id"]
                self.assertTrue(result["school_access_granted"])
                self.assertFalse(result["media_authorized"])
                with self.db() as conn:
                    cur=conn.cursor()
                    self.assertEqual(self.store.dashboard_schools(cur,did,"e"),["school_a"])
                    self.assertEqual(self.store.dashboard_schools(cur,did,"d"),[])
                self.assertEqual(api.school_invites("school_a","p")["principal_action_count"],0)
                api.revoke("school_a",iid,"p")
                with self.db() as conn:
                    self.assertEqual(self.store.dashboard_schools(conn.cursor(),did,"e"),[])
            finally:
                with self.db() as conn:
                    cur=conn.cursor()
                    if did:
                        cur.execute("DELETE FROM verifyd_safety_district_applications WHERE district_id=%s",(did,))
                        cur.execute("DELETE FROM verifyd_safety_district_invitations WHERE district_id=%s",(did,))
                        cur.execute("DELETE FROM verifyd_safety_district_school_links WHERE district_id=%s",(did,))
                        cur.execute("DELETE FROM verifyd_safety_district_members WHERE district_id=%s",(did,))
                        cur.execute("DELETE FROM verifyd_safety_districts WHERE district_id=%s",(did,))
                    cur.execute("""INSERT INTO verifyd_safety_district_school_links
                        (school_id,district_id,proposed_by,school_accepted_at,district_accepted_at,
                        verified_at,verified_by,dashboard_allowed)
                        VALUES('school_a','district','p',NOW(),NOW(),NOW(),'owner',TRUE)
                        ON CONFLICT(school_id) DO NOTHING""")

    def test_principal_action_badge_clears_after_advance_approval_and_email_recovery(self):
        api=self.api
        iid=api.invite("school_a",api.Invite(full_name="Badge Example",
            email="e@example.invalid",role="deputy"),"p")["invitation_id"]
        result=api.school_invites("school_a","p")
        self.assertEqual(result["principal_action_count"],1)
        self.assertEqual(result["configured_invitation_count"],0)
        self.assertEqual(result["pending_advance_approval_count"],1)
        api.preapprove("school_a",iid,"p")
        result=api.school_invites("school_a","p")
        self.assertEqual(result["principal_action_count"],1) # failed email still needs attention
        self.assertEqual(result["configured_invitation_count"],1)
        self.assertEqual(result["pending_advance_approval_count"],0)
        self.assertEqual(result["conditional_approval_waiting_count"],1)
        with self.db() as conn:
            conn.cursor().execute("UPDATE verifyd_safety_district_invitations SET email_status='provider_accepted' WHERE invitation_id=%s",(iid,))
        result=api.school_invites("school_a","p")
        self.assertEqual(result["principal_action_count"],0)
        self.assertEqual(result["pending_recipient_count"],1)
        self.assertEqual(result["configured_invitation_count"],1)
        self.assertEqual(result["pending_approval_count"],0)
        self.assertEqual(result["conditional_approval_waiting_count"],1)
        with self.db() as conn:
            self.assertEqual(self.store.dashboard_schools(conn.cursor(),"district","e"),[])
        api.revoke("school_a",iid,"p")
        result=api.school_invites("school_a","p")
        self.assertEqual(result["principal_action_count"],0)
        self.assertEqual(result["configured_invitation_count"],0)

    def test_conditional_principal_approval_keeps_independent_gates(self):
        api=self.api
        result=api.invite("school_a",api.Invite(full_name="Conditional Example",
            email="e@example.invalid",role="deputy"),"p")
        iid=result["invitation_id"]
        with self.assertRaises(HTTPException):
            api.preapprove("school_a",iid,"d")
        with self.assertRaises(HTTPException):
            api.preapprove("school_b",iid,"p")
        result=api.preapprove("school_a",iid,"p")
        self.assertTrue(result["conditional_approval_recorded"])
        self.assertFalse(result["school_access_granted"])
        current=api.school_invites("school_a","p")
        row=current["invitations"][0]
        self.assertIsNotNone(row["conditional_approved_at"])
        self.assertIsNone(row["approved_at"])
        self.assertIsNone(row["accepted_at"])
        self.assertEqual(current["pending_recipient_count"],1)
        self.assertEqual(current["pending_approval_count"],0)
        with self.assertRaises(HTTPException):
            api.accept_invite(iid,api.Acceptance(district_id="district"),"d")
        with self.assertRaises(HTTPException):
            api.accept_invite(iid,api.Acceptance(district_id="district"),"e")
        with self.db() as conn:
            cur=conn.cursor()
            cur.execute("""INSERT INTO verifyd_safety_district_members
                (district_id,identity_id,role,verified_at,verified_by,accepted_at)
                VALUES('district','e','deputy',NOW(),'owner',NOW())""")
            self.assertEqual(self.store.dashboard_schools(cur,"district","e"),[])
        # A newly established link must remain unverified even after the two
        # parties' acceptance. Restore the shared synthetic fixture afterward.
        with self.db() as conn:
            conn.cursor().execute("DELETE FROM verifyd_safety_district_school_links WHERE school_id='school_a'")
        try:
            result=api.accept_invite(iid,api.Acceptance(district_id="district"),"e")
            self.assertTrue(result["principal_approved"])
            self.assertFalse(result["school_access_granted"])
            with self.db() as conn:
                cur=conn.cursor()
                self.assertEqual(self.store.dashboard_schools(cur,"district","e"),[])
                cur.execute("SELECT verified_at,dashboard_allowed FROM verifyd_safety_district_school_links WHERE school_id='school_a'")
                row=cur.fetchone()
                self.assertIsNone(row["verified_at"])
                self.assertFalse(row["dashboard_allowed"])
            with self.assertRaises(HTTPException):
                api.verify_link("school_a",api.LinkReview(authority_verified=True),"p")
            api.verify_link("school_a",api.LinkReview(authority_verified=True),"owner")
            with self.db() as conn:
                self.assertEqual(self.store.dashboard_schools(conn.cursor(),"district","e"),["school_a"])
            api.revoke("school_a",iid,"p")
            with self.db() as conn:
                self.assertEqual(self.store.dashboard_schools(conn.cursor(),"district","e"),[])
        finally:
            with self.db() as conn:
                cur=conn.cursor()
                cur.execute("DELETE FROM verifyd_safety_district_school_links WHERE school_id='school_a'")
                cur.execute("""INSERT INTO verifyd_safety_district_school_links
                    (school_id,district_id,proposed_by,school_accepted_at,district_accepted_at,
                    verified_at,verified_by,dashboard_allowed)
                    VALUES('school_a','district','p',NOW(),NOW(),NOW(),'owner',TRUE)""")

    def test_conditional_approval_rechecks_principal_and_expiry(self):
        api=self.api
        iid=api.invite("school_a",api.Invite(full_name="Conditional Example",
            email="e@example.invalid",role="deputy"),"p")["invitation_id"]
        api.preapprove("school_a",iid,"p")
        with self.db() as conn:
            cur=conn.cursor()
            cur.execute("""INSERT INTO verifyd_safety_district_members
                (district_id,identity_id,role,verified_at,verified_by,accepted_at)
                VALUES('district','e','deputy',NOW(),'owner',NOW())""")
            cur.execute("UPDATE verifyd_identities SET status='disabled' WHERE id='p'")
        try:
            result=api.accept_invite(iid,api.Acceptance(district_id="district"),"e")
            self.assertFalse(result["principal_approved"])
            with self.db() as conn:
                self.assertEqual(self.store.dashboard_schools(conn.cursor(),"district","e"),[])
        finally:
            with self.db() as conn:
                conn.cursor().execute("UPDATE verifyd_identities SET status='active' WHERE id='p'")
        api.approve("school_a",iid,"p")
        with self.db() as conn:
            self.assertEqual(self.store.dashboard_schools(conn.cursor(),"district","e"),["school_a"])
        api.revoke("school_a",iid,"p")
        other=api.invite("school_a",api.Invite(full_name="Expired Example",
            email="d@example.invalid",role="superintendent"),"p")["invitation_id"]
        with self.db() as conn:
            conn.cursor().execute("UPDATE verifyd_safety_district_invitations SET expires_at=NOW()-interval '1 second' WHERE invitation_id=%s",(other,))
        with self.assertRaises(HTTPException):
            api.preapprove("school_a",other,"p")

    def test_invitation_identity_and_independent_member_workflow(self):
        api=self.api
        with self.assertRaises(HTTPException) as err:
            api.invite("school_a",api.Invite(full_name="Example Person",email="e@example.invalid",handle="district",role="deputy"),"p")
        self.assertEqual(err.exception.status_code,422)
        result=api.invite("school_a",api.Invite(full_name="Example Person",email="e@example.invalid",role="deputy"),"p")
        iid=result["invitation_id"]
        self.assertFalse(result["school_access_granted"])
        self.assertEqual(result["handle_status"],"assigned_after_verification")
        counts=api.school_invites("school_a","p")
        self.assertEqual(counts["pending_approval_count"],0)
        self.assertEqual(counts["pending_recipient_count"],1)
        self.assertEqual(counts["pending_invitation_count"],1)
        self.assertEqual(counts["pending_email_failure_count"],1)
        with self.assertRaises(HTTPException):
            api.school_invites("school_a","d")
        self.assertEqual(api.my_invites("d")["invitations"],[])
        self.assertEqual(api.my_invites("e")["invitations"][0]["linked_district_id"],"district")
        body=api.MemberRequest(authority_reference="https://example.invalid/authority")
        with self.assertRaises(HTTPException):
            api.request_membership(iid,body,"d")
        api.request_membership(iid,body,"e")
        self.assertEqual(api.member_requests("owner")["requests"][0]["invitation_id"],iid)
        with self.assertRaises(HTTPException):
            api.accept_invite(iid,api.Acceptance(district_id="district"),"e")
        self.assertEqual(api.school_invites("school_a","p")["pending_recipient_count"],1)
        with self.assertRaises(HTTPException):
            api.review_membership(iid,api.MemberDecision(decision="approve"),"owner")
        with self.assertRaises(HTTPException):
            api.review_membership(iid,api.MemberDecision(decision="approve",authority_verified=True),"p")
        api.review_membership(iid,api.MemberDecision(decision="approve",authority_verified=True),"owner")
        with self.db() as conn:
            cur=conn.cursor()
            self.assertEqual(self.store.dashboard_schools(cur,"district","e"),[])
            cur.execute("UPDATE verifyd_safety_district_members SET accepted_at=NOW() WHERE identity_id='e'")
        api.accept_invite(iid,api.Acceptance(district_id="district"),"e")
        counts=api.school_invites("school_a","p")
        self.assertEqual(counts["pending_approval_count"],1)
        self.assertEqual(counts["pending_recipient_count"],0)
        self.assertEqual(counts["pending_invitation_count"],1)
        self.assertEqual(counts["pending_email_failure_count"],0)
        with self.db() as conn:
            cur=conn.cursor()
            self.assertEqual(self.store.dashboard_schools(cur,"district","e"),[])
            cur.execute("SELECT handle_lower FROM verifyd_safety_district_invitations WHERE invitation_id=%s",(iid,))
            self.assertEqual(cur.fetchone()["handle_lower"],"existing")
        api.approve("school_a",iid,"p")
        self.assertEqual(api.school_invites("school_a","p")["pending_invitation_count"],0)
        with self.db() as conn:
            self.assertEqual(self.store.dashboard_schools(conn.cursor(),"district","e"),["school_a"])
        api.revoke("school_a",iid,"p")
        with self.db() as conn:
            self.assertEqual(self.store.dashboard_schools(conn.cursor(),"district","e"),[])

    def test_auto_handle_shape_and_otp_delegation(self):
        import re
        api=self.api
        for role,prefix in (("superintendent","SUP"),("deputy","DEP"),("safety_coordinator","DSC"),("communications","DCS")):
            self.assertRegex(api.new_district_handle(role),r"^VFD_"+prefix+r"[0-9A-F]{12}$")
        from unittest.mock import Mock
        claim=Mock(return_value={"created":True,"identity":{"handle":"@VFD_SUP123456789ABC"}})
        avail=Mock(return_value={"available":True})
        identity=types.SimpleNamespace(claim_identity=claim,ClaimIdentityRequest=lambda **kw:kw,handle_availability=avail)
        payload=api.InviteClaim(invitation_id="dinv_"+"a"*32,email="d@example.invalid",code="123456",display_name="Example Person",confirm_registration=True)
        with patch.dict(sys.modules,{"trust_voice_identity":identity}),patch.object(api,"onboarding_invitation",return_value=("d@example.invalid",{"role":"superintendent","handle_lower":""})):
            result=api.invitation_registration_claim(payload)
            self.assertFalse(result["school_access_granted"])
            self.assertEqual(claim.call_args.args[0]["code"],"123456")
            self.assertEqual(claim.call_args.args[0]["email"],"d@example.invalid")
        claim.reset_mock()
        with patch.dict(sys.modules,{"trust_voice_identity":identity}),patch.object(api,"onboarding_invitation",return_value=("d@example.invalid",{"role":"superintendent","handle_lower":"district"})):
            with self.assertRaises(HTTPException):
                api.invitation_registration_claim(payload)
        claim.assert_not_called()

    def test_district_email_recovery_preserves_invitation_and_permissions(self):
        from unittest.mock import Mock
        # The isolated loader restores sys.modules; use the same exception class
        # imported by the adapter, not a separately reloaded urllib module.
        api=self.api
        body=api.Invite(full_name="Email Recovery Fixture",email="recover@example.invalid",role="superintendent")
        with patch.dict(os.environ,{"RESEND_API_KEY":"synthetic-only"}),patch.object(api.urlrequest,"urlopen",side_effect=api.HTTPError("https://example.invalid",403,"Forbidden",None,None)) as sender:
            first=api.invite("school_a",body,"p")
            self.assertEqual(first["email_status"],"failed")
            req=sender.call_args.args[0]
            self.assertEqual(req.get_header("User-agent"),"VeriFYD-Safety-Transactional/1.0")
            self.assertEqual(req.get_header("Idempotency-key"),first["invitation_id"])
            original_body=req.data
        with self.db() as conn:
            cur=conn.cursor()
            cur.execute("SELECT email_attempts,email_failure_category,expires_at FROM verifyd_safety_district_invitations WHERE invitation_id=%s",(first["invitation_id"],))
            row=cur.fetchone()
            expiry=row["expires_at"]
            self.assertEqual(row["email_attempts"],1)
            self.assertEqual(row["email_failure_category"],"provider_http_403")
        with self.assertRaises(HTTPException) as err:
            api.invite("school_a",body,"p")
        self.assertEqual(err.exception.status_code,429)
        with self.db() as conn:
            conn.cursor().execute("UPDATE verifyd_safety_district_invitations SET email_last_attempt_at=NOW()-interval '2 minutes' WHERE invitation_id=%s",(first["invitation_id"],))
        with self.assertRaises(HTTPException):
            api.invite("school_a",body,"d")
        with self.assertRaises(HTTPException):
            api.invite("school_a",api.Invite(full_name=body.full_name,email=body.email,role="deputy"),"p")
        response=Mock(status=200)
        response.read.return_value=b'{"id":"synthetic-provider-id"}'
        from unittest.mock import MagicMock
        manager=MagicMock()
        manager.__enter__.return_value=response
        with patch.dict(os.environ,{"RESEND_API_KEY":"synthetic-only"}),patch.object(api.urlrequest,"urlopen",return_value=manager) as sender:
            retry=api.invite("school_a",body,"p")
            self.assertEqual(retry["invitation_id"],first["invitation_id"])
            self.assertEqual(retry["email_status"],"provider_accepted")
            self.assertTrue(retry["email_retried"])
            self.assertFalse(retry["school_access_granted"])
            self.assertEqual(sender.call_args.args[0].data,original_body)
            self.assertEqual(sender.call_args.args[0].get_header("Idempotency-key"),first["invitation_id"])
        with self.db() as conn:
            cur=conn.cursor()
            cur.execute("SELECT email_attempts,email_failure_category,expires_at,accepted_at,approved_at FROM verifyd_safety_district_invitations WHERE invitation_id=%s",(first["invitation_id"],))
            row=cur.fetchone()
            self.assertEqual(row["email_attempts"],2)
            self.assertIsNone(row["email_failure_category"])
            self.assertEqual(row["expires_at"],expiry)
            self.assertIsNone(row["accepted_at"])
            self.assertIsNone(row["approved_at"])
        with self.assertRaises(HTTPException) as err:
            api.invite("school_a",body,"p")
        self.assertEqual(err.exception.status_code,409)

if __name__=="__main__":
    unittest.main()
