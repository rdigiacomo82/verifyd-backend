"""Offline FastAPI checks. SQLite exercises the real eligibility SQL, not PostgreSQL locks."""
import importlib.util
import json
import sqlite3
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
BASE = "/trust-voice/school-safety/schools/s/broadcasts"
CLASS = {"classroom": {"grade_label": " 6 ", "class_label": " Blue "}}


class Cursor(sqlite3.Cursor):
    def execute(self, sql, args=()):
        if sql == "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY":
            self.connection.snapshots += 1
            return super().execute("SELECT 1")
        if "pg_advisory_xact_lock" in sql:
            return super().execute("SELECT 1")
        if "kind=ANY(%s)" in sql:
            sql = sql.replace("kind=ANY(%s)", "kind IN (SELECT value FROM json_each(%s))")
            args = (*args[:-2], json.dumps(args[-2]), args[-1])
        if "unnest(" in sql:
            alert, ids, roles = args
            return self.executemany("INSERT INTO verifyd_safety_broadcast_recipients VALUES (?,?,?)",
                                    [(alert, i, role) for i, role in zip(ids, roles, strict=True)])
        return super().execute(sql.replace("%s", "?"), args)


class DB(sqlite3.Connection):
    snapshots = 0

    def cursor(self):
        return super().cursor(factory=Cursor)


def actor(token):
    if not token:
        raise HTTPException(401)
    return {"id": token}


class BroadcastPreviewTest(unittest.TestCase):
    def setUp(self):
        db = self.db = sqlite3.connect(":memory:", factory=DB, check_same_thread=False)
        self.addCleanup(db.close)
        db.row_factory = lambda cur, row: dict(zip([x[0] for x in cur.description], row))
        db.executescript("""
            CREATE TABLE verifyd_safety_training_members(school_id,identity_id,role,response_accepted_at,staff_accepted_at);
            CREATE TABLE verifyd_identities(id,status,email_verified);
            CREATE TABLE verifyd_safety_school_admin_delegations(school_id,identity_id,accepted_at,revoked_at);
            CREATE TABLE verifyd_safety_training_guardians(school_id,child_id,guardian_id);
            CREATE TABLE verifyd_safety_training_signoffs(school_id,actor_id,subject_id,kind,policy_version,revoked_at);
            CREATE TABLE verifyd_safety_comms_student_groups(school_id,student_id,grade_label,class_label);
            CREATE TABLE verifyd_safety_broadcast_authorizations(school_id,principal_id,policy_version,revoked_at);
            CREATE TABLE verifyd_safety_broadcasts(alert_id,school_id,sender_id,client_id,audience,category,
                instructions,grade_label,class_label,attention_repeat,UNIQUE(school_id,sender_id,client_id));
            CREATE TABLE verifyd_safety_broadcast_recipients(alert_id,recipient_id,role_kind,PRIMARY KEY(alert_id,recipient_id));
            INSERT INTO verifyd_safety_training_members VALUES
                ('s','lead','principal',NULL,NULL), ('s','backup','responder',NULL,NULL),
                ('s','first','responder','ok',NULL), ('s','teacher','responder',NULL,'ok'),
                ('s','waiting','responder',NULL,NULL),('s','alice','student',NULL,NULL),
                ('s','bob','student',NULL,NULL),('s','unsigned','student',NULL,NULL),
                ('s','family','guardian',NULL,NULL),('other','outside','principal',NULL,NULL);
            INSERT INTO verifyd_identities SELECT identity_id,'active',1 FROM verifyd_safety_training_members;
            UPDATE verifyd_identities SET status='supervised_child',email_verified=0 WHERE id='alice';
            INSERT INTO verifyd_safety_school_admin_delegations VALUES ('s','backup','ok',NULL);
            INSERT INTO verifyd_safety_training_guardians VALUES ('s','alice','family');
            INSERT INTO verifyd_safety_training_signoffs VALUES
                ('s','alice','alice','student','test',NULL), ('s','bob','bob','student','test',NULL),
                ('s','family','alice','guardian','test',NULL);
            INSERT INTO verifyd_safety_comms_student_groups VALUES ('s','alice','6','Blue'),('s','bob','7','Blue');
        """)
        spec = importlib.util.spec_from_file_location("preview_fixture", ROOT / "trust_voice_school_broadcasts.py")
        b = self.b = importlib.util.module_from_spec(spec)
        self.enterContext(patch.dict(sys.modules, {spec.name:b}))
        with patch.dict(sys.modules, {
            "database": NS(get_db=lambda:db),
            "trust_voice_school_safety_training": NS(_actor=actor, _audit=Mock()),
            "trust_voice_school_safety_consents": NS(_school_accepted=lambda *_:True, POLICY_VERSION="test"),
            "trust_voice_school_principal_alerts": NS(_schema=None, _auto_ready=lambda *_:True, _readiness=None),
            "trust_voice_push": NS(notify_identity_push=Mock(side_effect=AssertionError("No real delivery"))),
            "safety_attention_policy": NS(attention_schools=lambda:set(), attention_enabled=lambda *_:False),
            "safety_delivery_logging": NS(delivery_logger=Mock()),
        }):
            spec.loader.exec_module(b)
        db.execute("INSERT INTO verifyd_safety_broadcast_authorizations VALUES ('s','lead',?,NULL)", (b.VERSION,))
        db.commit()
        b.schema, b.dispatch_pending = Mock(), Mock()
        b.enabled = b.extensions_enabled = lambda:True
        app = FastAPI()
        app.include_router(b.router)
        self.client = self.enterContext(TestClient(app))
        self.send = {"client_id":str(uuid4()), "category":"fire", "hold_confirmed":True}

    def post(self, body, path="/preview", status=200, user="lead"):
        result = self.client.post(BASE+path, json=body, headers={"Authorization":user})
        self.assertEqual(result.status_code, status, result.text)
        if status == 200 and path == "/preview":
            self.assertEqual(result.headers["cache-control"], "no-store")
        return result.json()

    def test_counts_read_only_scoped_by_school_role_signoff_and_class(self):
        initial = self.db.total_changes
        staff = {"admin":1, "response":1, "staff":1}
        for scope, counts in [
            ({"audience":"staff"}, staff), ({}, staff|{"student":2}),
            ({"audience":"guardians"}, staff|{"guardian":1}),
            ({"audience":"everyone"}, staff|{"student":2,"guardian":1}),
            (CLASS, staff|{"student":1}),
        ]:
            data = self.post(scope)
            self.assertRegex(data.pop("audience_version"), "^[0-9a-f]{64}$")
            self.assertEqual(data, {"ok":True, "recipient_count":sum(counts.values()), "recipient_role_counts":counts})
        self.assertEqual(self.db.snapshots, 5)
        self.assertEqual(self.db.total_changes, initial)
        for fn in (self.b.schema, self.b.dispatch_pending, self.b._audit, self.b.notify_identity_push):
            fn.assert_not_called()

    def test_reject_unknown_filters_and_malformed_versions_before_processing(self):
        for unknown in ({"recipient_ids":["alice"]}, {"test_only":True}, {"classroom":{"class_label":"Blue","grade":"6"}}):
            self.post(unknown, status=422)
            self.post(self.send|unknown, "", 422)
        self.post(self.send|{"audience_version":""}, "", 422)
        self.post({"client_id":str(uuid4()), "hold_confirmed":True, "audience":"staff"}, "/a/all-clear", 422)
        self.b.schema.assert_not_called()
        self.b.dispatch_pending.assert_not_called()

    def test_permissions_and_readiness_match_send(self):
        def both(scope, status, user="lead"):
            p = self.post(scope, status=status, user=user)
            self.assertEqual(self.post(self.send|scope, "", status, user), p)
        both({}, 401, "")
        for user in ("outside","family","alice","waiting"):
            both({}, 403, user)
        both({"audience":"guardians"}, 403, "teacher")
        both(CLASS, 403, "teacher")
        self.post({"audience":"staff"}, user="teacher")
        self.b.extensions_enabled = lambda:False
        both(CLASS, 403)
        self.db.execute("DELETE FROM verifyd_safety_broadcast_authorizations")
        self.db.commit()
        both({}, 409)
        self.b.enabled = lambda:False
        both({}, 503)
        self.b.dispatch_pending.assert_not_called()

    def test_same_count_substitution_then_idempotent_retry_and_legacy_send(self):
        before = self.post(CLASS)
        self.assertEqual(before, self.post({"classroom":{"grade_label":"6","class_label":"Blue"}}))
        self.db.execute("UPDATE verifyd_safety_comms_student_groups SET grade_label=CASE grade_label WHEN '6' THEN '7' ELSE '6' END")
        self.db.commit()
        after = self.post(CLASS)
        self.assertEqual(before["recipient_role_counts"], after["recipient_role_counts"])
        self.assertNotEqual(before["audience_version"], after["audience_version"])
        body = self.send|CLASS|{"audience_version":before["audience_version"]}
        self.assertEqual(self.post(body, "", 409)["detail"]["error"], "broadcast_audience_changed")
        self.b.dispatch_pending.assert_not_called()
        self.b._audit.assert_not_called()
        body["audience_version"] = after["audience_version"]
        sent = self.post(body, "")
        self.assertEqual(sent["recipient_count"], after["recipient_count"])
        rows = self.db.execute("SELECT recipient_id FROM verifyd_safety_broadcast_recipients")
        self.assertEqual({r["recipient_id"] for r in rows}, {"backup","first","teacher","bob"})
        self.db.execute("DELETE FROM verifyd_safety_comms_student_groups")
        self.db.commit()
        retry = self.post(body, "")
        self.assertTrue(retry["duplicate"])
        self.assertEqual(retry["alert_id"], sent["alert_id"])
        self.assertEqual(self.post(body|{"category":"medical"}, "", 409)["detail"]["error"], "broadcast_id_conflict")
        self.assertEqual(self.post(body|{"client_id":str(uuid4())}, "", 409)["detail"]["error"], "broadcast_audience_changed")
        self.assertEqual(self.post(CLASS, status=409)["detail"]["error"], "broadcast_classroom_no_eligible_students")
        self.b.dispatch_pending.assert_called_once_with(sent["alert_id"])
        self.assertEqual(self.post(self.send|{"client_id":str(uuid4())}, "")["recipient_count"], 5)

    def test_fingerprint_covers_scope_and_roles_independent_of_row_order(self):
        version = self.b._audience_version
        rows = [{"identity_id":"x","kind":"student"}, {"identity_id":"y","kind":"staff"}]
        key = ["s","lead","students","6","Blue"]
        token = version(*key, rows)
        self.assertEqual(token, version(*key, rows[::-1]))
        for i in range(len(key)):
            self.assertNotEqual(token, version(*key[:i], "different", *key[i+1:], rows))
        rows[1]["kind"] = "response"
        self.assertNotEqual(token, version(*key, rows))

    def test_missing_students_and_capacity_fail_closed(self):
        token = self.post({})["audience_version"]
        self.db.execute("DELETE FROM verifyd_safety_training_signoffs WHERE kind='student'")
        self.db.commit()
        self.assertEqual(self.post(self.send|{"audience_version":token}, "", 409)["detail"]["error"], "broadcast_audience_changed")
        for scope in ({}, {"audience":"everyone"}):
            self.assertEqual(self.post(scope, status=409), self.post(self.send|scope, "", 409))
        self.b.roster = lambda *_:[{"identity_id":str(i),"kind":"student"} for i in range(5001)]
        self.assertEqual(self.post({}, status=409)["detail"]["error"], "broadcast_capacity_exceeded")
        self.b.dispatch_pending.assert_not_called()
