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

if __name__=="__main__":
    unittest.main()
