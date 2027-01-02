"""Isolated PostgreSQL integration. Inherits the existing CI-only local connection guard."""
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient

if __package__:
    from . import test_school_broadcast_postgres as pg
else:
    import test_school_broadcast_postgres as pg

BASE = "/trust-voice/school-safety/schools/a/broadcasts"
PREVIEW = {"audience":"everyone", "include_registration_gaps":True}
ROLE_PREVIEW = PREVIEW | {"include_role_counts":True}
SELECTION = {"audience":"everyone", "members":[
    {"handle":"@Test_s", "role":"student"},
    {"handle":"test_g", "role":"guardian"},
    {"handle":"test_a1", "role":"admin"},
]}


class RehearsalTest(unittest.TestCase):
    def setUp(self):
        fixture = self.fixture = pg.Integration()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        fixture.authorise()
        self.rows = fixture.rows
        self.rows("""ALTER TABLE verifyd_identities ADD COLUMN handle_lower TEXT;
                     UPDATE verifyd_identities SET handle_lower='test_'||id""")
        self.flags = dict(native=True, web=True, supervised_native=True, supervised_web=True)
        self.enterContext(patch.dict(sys.modules,{
            "trust_voice_safety_native_push":NS(enabled=lambda:self.flags["native"],
                                              student_enabled=lambda school:self.flags["supervised_native"]),
            "trust_voice_push":NS(_enabled=lambda:self.flags["web"], _configured=lambda:True,
                                  _student_push_enabled=lambda school:self.flags["supervised_web"]),
        }))
        self.enterContext(patch.object(pg.m, "schema", side_effect=AssertionError("Forbidden DDL")))
        self.audit = self.enterContext(patch.object(pg.m, "_audit", Mock()))
        self.push = self.enterContext(patch.object(pg.m, "dispatch_pending", Mock()))
        app = FastAPI()
        app.include_router(pg.m.router)
        self.client = self.enterContext(TestClient(app))

    def tearDown(self):
        self.audit.assert_not_called()
        self.push.assert_not_called()
        pg.m.notify_identity_push.assert_not_called()
        self.assertFalse(self.rows("SELECT 1 FROM verifyd_safety_broadcasts"))
        self.assertFalse(self.rows("SELECT 1 FROM verifyd_safety_broadcast_recipients"))

    def post(self, body, path="/rehearsal", status=200, user="p"):
        resp = self.client.post(BASE+path, json=body, headers={"Authorization":user})
        self.assertEqual(resp.status_code, status, resp.text)
        if status == 200:
            self.assertIn("no-store",resp.headers["Cache-Control"])
            self.assertIn("Authorization",resp.headers["Vary"])
        return resp.json()

    def test_principal_only_no_contact_missing_wrong_role_and_other_school_match_nothing(self):
        body = SELECTION | {"members":SELECTION["members"] + [
            {"handle":"test_su","role":"student"},       # unsigned
            {"handle":"test_t","role":"response"},       # wrong role
            {"handle":"test_pb","role":"admin"},         # other school
            {"handle":"test_p","role":"admin"},          # sender
            {"handle":"missing","role":"guardian"},
        ]}
        self.assertEqual(self.post(body), {
            "ok":True, "rehearsal_only":True, "notifications_sent":0,
            "member_eligible":[True,True,True,False,False,False,False,False],
            "full_scope_count":5, "additional_recipient_count":2,
            "full_scope_role_counts":{"student":1,"guardian":1,"admin":1,"staff":2},
        })
        self.assertEqual(self.post(SELECTION|{"audience":"staff"})["member_eligible"],[False,False,True])
        for user in ("a1","t","g","s","pb"):
            self.post(body,status=403,user=user)
            self.post(PREVIEW,"/preview",403,user)
        self.rows("DELETE FROM verifyd_safety_broadcast_authorizations")
        self.post(body,status=409)
        self.post(PREVIEW,"/preview",409)

    def test_rehearsal_fields_are_never_sending_filters(self):
        for invalid in ({"members":SELECTION["members"]}, SELECTION|{"members":[]},
                        SELECTION|{"members":[{"handle":"a@example.test","role":"admin"}]},
                        SELECTION|{"members":[{"handle":f"person{i}","role":"admin"} for i in range(11)]},
                        SELECTION|{"members":SELECTION["members"]+[{"handle":"TEST_S","role":"student"}]},
                        SELECTION|{"hold_confirmed":True}, SELECTION|{"client_id":str(uuid4())}):
            self.post(invalid,status=422)
        for rehearsal in (SELECTION, PREVIEW):
            self.post(rehearsal | {"client_id":str(uuid4()),"category":"fire","hold_confirmed":True}, "",422)
        self.post(PREVIEW|{"include_registration_gaps":"yes"}, "/preview",422)

    def test_deduplicated_native_web_and_supervised_registrations(self):
        self.rows("""
            CREATE TABLE verifyd_voice_sessions(identity_id TEXT,session_id TEXT,revoked_at TIMESTAMPTZ);
            CREATE TABLE verifyd_safety_native_devices(identity_id TEXT,session_id TEXT,transport TEXT);
            CREATE TABLE verifyd_safety_student_native_devices(identity_id TEXT,session_hash TEXT,school_id TEXT,transport TEXT);
            CREATE TABLE verifyd_voice_push_subscriptions(identity_id TEXT,session_id TEXT,disabled_at TIMESTAMPTZ,
                student_school_id TEXT,student_session_hash TEXT);
            CREATE TABLE verifyd_safety_student_device_sessions(student_id TEXT,session_hash TEXT,school_id TEXT,
                revoked_at TIMESTAMPTZ,expires_at TIMESTAMPTZ);
            INSERT INTO verifyd_voice_sessions VALUES ('t','a',NULL),('t2','b',NOW()),('a1','c',NULL),('p','d',NULL);
            INSERT INTO verifyd_safety_native_devices VALUES
                ('t','a','apns-production'),('t','a','fcm'),('t2','b','fcm'),('p','d','fcm'),('a1','a','fcm');
            INSERT INTO verifyd_voice_push_subscriptions VALUES
                ('a1','c',NULL,NULL,NULL),('g',NULL,NULL,NULL,NULL),('t','a',NULL,NULL,NULL),
                ('t2','b',NULL,NULL,NULL),('t2',NULL,NOW(),NULL,NULL),('s',NULL,NULL,'a','expired');
            INSERT INTO verifyd_safety_student_device_sessions VALUES
                ('s','ok','a',NULL,NOW()+INTERVAL '1 hour'),('s','expired','a',NULL,NOW()-INTERVAL '1 hour'),
                ('s','wrong-school','b',NULL,NOW()+INTERVAL '1 hour');
            INSERT INTO verifyd_safety_student_native_devices VALUES
                ('s','ok','a','fcm'),('s','expired','a','fcm'),('s','wrong-school','b','fcm')
        """)
        def counts():
            return self.post(PREVIEW, "/preview")["registration_gaps"]
        self.assertEqual(counts(), {
            "status":"counted","native_enabled":True,"web_enabled":True,
            "supervised_native_included":True,"supervised_web_included":True,
            "accounts_with_native":2,"accounts_without_native":3,
            "accounts_with_web":3,"accounts_with_any":4,"accounts_without_any":1,
        })
        self.flags["supervised_native"] = False
        self.assertEqual(counts()["accounts_without_any"],2)
        self.rows("UPDATE verifyd_voice_push_subscriptions SET student_session_hash='ok' WHERE identity_id='s'")
        self.assertEqual(counts()["accounts_with_web"],4)
        self.rows("UPDATE verifyd_safety_student_device_sessions SET revoked_at=NOW() WHERE session_hash='ok'")
        self.flags["supervised_native"] = True
        changed = counts()
        self.assertEqual((changed["accounts_with_web"],changed["accounts_with_native"]),(3,1))
        self.flags["native"] = False
        self.assertIsNone(counts()["accounts_without_native"])

    def test_unavailable_is_unknown_and_default_response_unchanged(self):
        preview = self.post({"audience":"everyone"}, "/preview")
        self.assertNotIn("registration_gaps",preview)
        missing = self.post(PREVIEW,"/preview")
        self.assertEqual(preview["audience_version"],missing["audience_version"])
        self.assertEqual(missing["registration_gaps"]["status"],"unavailable")
        self.assertNotIn("accounts_without_any",missing["registration_gaps"])

    def test_role_counts_require_principal_and_both_explicit_flags(self):
        roles_only = {"audience":"everyone", "include_role_counts":True}
        self.post(roles_only,"/preview",422)
        for value in ("true",1,None):
            self.post(PREVIEW | {"include_role_counts":value},"/preview",422)
        for user in ("a1","t","g","s","pb"):
            for body in (roles_only,ROLE_PREVIEW):
                self.post(body,"/preview",403,user)
        self.post(SELECTION | {"include_role_counts":True},status=422)
        self.post(roles_only | {"client_id":str(uuid4()),"category":"fire","hold_confirmed":True},"",422)
        missing = self.post(ROLE_PREVIEW,"/preview")["registration_gaps"]
        self.assertEqual(missing["status"],"unavailable")
        self.assertNotIn("by_role",missing)
        self.flags.update(native=False,web=False)
        disabled = self.post(ROLE_PREVIEW,"/preview")["registration_gaps"]
        self.assertEqual(disabled["status"],"disabled")
        self.assertNotIn("by_role",disabled)

    def test_six_account_role_counts_deduplicate_devices_and_respect_scope(self):
        self.rows("""
            DELETE FROM verifyd_safety_training_members WHERE identity_id='t2';
            UPDATE verifyd_safety_training_members SET response_accepted_at=NOW() WHERE identity_id='t';
            INSERT INTO verifyd_safety_training_signoffs VALUES
                ('a','su','su','student','synthetic',NULL),('a','gu','su','guardian','synthetic',NULL);
            INSERT INTO verifyd_safety_training_guardians VALUES('a','su','gu');
            CREATE TABLE verifyd_voice_sessions(identity_id TEXT,session_id TEXT,revoked_at TIMESTAMPTZ);
            CREATE TABLE verifyd_safety_native_devices(identity_id TEXT,session_id TEXT,transport TEXT);
            CREATE TABLE verifyd_safety_student_native_devices(identity_id TEXT,session_hash TEXT,school_id TEXT,transport TEXT);
            CREATE TABLE verifyd_voice_push_subscriptions(identity_id TEXT,session_id TEXT,disabled_at TIMESTAMPTZ,
                student_school_id TEXT,student_session_hash TEXT);
            CREATE TABLE verifyd_safety_student_device_sessions(student_id TEXT,session_hash TEXT,school_id TEXT,
                revoked_at TIMESTAMPTZ,expires_at TIMESTAMPTZ);
            INSERT INTO verifyd_voice_sessions VALUES ('a1','live',NULL),('p','sender',NULL),('gu','expired',NOW());
            INSERT INTO verifyd_safety_native_devices VALUES
                ('a1','live','apns-production'),('a1','live','apns-production'),('a1','live','fcm'),
                ('p','sender','fcm'),('gu','expired','fcm');
            INSERT INTO verifyd_voice_push_subscriptions VALUES ('a1','live',NULL,NULL,NULL),('g',NULL,NOW(),NULL,NULL);
            INSERT INTO verifyd_safety_student_device_sessions VALUES
                ('s','current','a',NULL,NOW()+INTERVAL '1 hour'),('su','elsewhere','b',NULL,NOW()+INTERVAL '1 hour');
            INSERT INTO verifyd_safety_student_native_devices VALUES ('su','elsewhere','b','fcm');
        """)
        def summary(eligible,registered):
            return {"eligible":eligible,"registered":registered,"missing":eligible-registered}
        def check(audience,expected):
            plain=self.post(PREVIEW | {"audience":audience},"/preview")
            report=self.post(ROLE_PREVIEW | {"audience":audience},"/preview")
            by_role=report["registration_gaps"].pop("by_role")
            self.assertEqual(report,plain)
            self.assertEqual(by_role,dict(zip(("staff","student","guardian"),expected)))
            self.assertEqual(sum(x["registered"] for x in by_role.values()),plain["registration_gaps"]["accounts_with_any"])
        empty=summary(0,0)
        none,one,both=(summary(2,n) for n in range(3))
        check("everyone",(one,none,none))
        check("staff",(one,empty,empty))
        self.rows("""INSERT INTO verifyd_safety_student_native_devices VALUES ('s','current','a','fcm');
            INSERT INTO verifyd_voice_push_subscriptions VALUES ('g',NULL,NULL,NULL,NULL),('s',NULL,NULL,'a','current');
            INSERT INTO verifyd_voice_sessions VALUES ('t','ready',NULL);
            INSERT INTO verifyd_safety_native_devices VALUES ('t','ready','fcm');""")
        check("everyone",(both,one,one))
        check("students",(both,one,empty))
        check("guardians",(both,empty,one))
        self.flags.update(supervised_web=False,supervised_native=False)
        check("everyone",(both,none,one))
