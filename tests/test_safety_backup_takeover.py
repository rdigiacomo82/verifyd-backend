"""Fictional staff exercises. Real FastAPI routes, role and assignment checks.
SQLite cannot verify PostgreSQL locks. Competing requests use stale snapshots.
"""
import importlib.util
import re
import sqlite3
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
BASE = "/trust-voice/school-safety/schools/s/broadcasts"


class Cursor(sqlite3.Cursor):
    def execute(self, sql, args=()):
        sql = re.sub(r" FOR (UPDATE|SHARE)( OF [a-z,]+)?$", "", sql)
        sql = re.sub(r"NOW\(\)-INTERVAL '([0-9]+ [a-z]+)'", r"datetime('now','-\1')", sql)
        sql = sql.replace("=ANY(p.responder_ids)", " IN (SELECT value FROM json_each(p.responder_ids))")
        return super().execute(sql.replace("%s", "?").replace("NOW()", "datetime('now')"), args)


class DB(sqlite3.Connection):
    def cursor(self):
        return super().cursor(factory=Cursor)


class BackupTakeoverTest(unittest.TestCase):
    def setUp(self):
        db = self.db = sqlite3.connect(":memory:", factory=DB, check_same_thread=False)
        self.addCleanup(db.close)
        db.row_factory = lambda cur, row: dict(zip([x[0] for x in cur.description], row))
        db.create_function("clock_timestamp", 0, lambda: "after")
        db.executescript("""
            CREATE TABLE verifyd_safety_broadcasts(
                alert_id TEXT PRIMARY KEY,school_id,sender_id,client_id,category,audience,
                instructions,created_at,closed_at,grade_label,class_label,parent_alert_id,
                district_origin_id,backup_escalated_at,attention_repeat,coordinator_id,
                coordinator_accepted_at);
            CREATE TABLE verifyd_safety_broadcast_recipients(
                alert_id,recipient_id,role_kind,provider_accepted_at,acknowledged_at,revoked_at,
                attempts,backup_claimed_at,backup_queued_at,backup_provider_accepted_at,
                PRIMARY KEY(alert_id,recipient_id));
            CREATE TABLE verifyd_safety_broadcast_replies(alert_id,recipient_id,body,created_at);
            CREATE TABLE verifyd_safety_broadcast_response_policies(school_id,enabled,responder_ids);
            CREATE TABLE verifyd_safety_training_members(school_id,identity_id,role,response_accepted_at,staff_accepted_at);
            CREATE TABLE verifyd_identities(id,status,email_verified,handle);
            CREATE TABLE verifyd_safety_school_admin_delegations(school_id,identity_id,accepted_at,revoked_at);
            CREATE TABLE verifyd_safety_training_guardians(school_id,child_id,guardian_id);
            CREATE TABLE verifyd_safety_training_signoffs(school_id,actor_id,subject_id,kind,policy_version,revoked_at);
            INSERT INTO verifyd_safety_training_members VALUES
                ('s','lead','principal',NULL,NULL), ('s','alt','responder','ok',NULL),
                ('s','deputy','responder',NULL,NULL), ('s','other','responder','ok',NULL),
                ('s','teacher','responder',NULL,'ok');
            INSERT INTO verifyd_identities SELECT identity_id,'active',1,identity_id FROM verifyd_safety_training_members;
            INSERT INTO verifyd_safety_school_admin_delegations VALUES ('s','deputy','ok',NULL);
            INSERT INTO verifyd_safety_broadcast_response_policies VALUES('s',1,'["alt","deputy"]');
            INSERT INTO verifyd_safety_broadcasts(alert_id,school_id,sender_id,category,audience,
                instructions,created_at,coordinator_id,coordinator_accepted_at)
                VALUES ('a','s','lead','fire','staff','TEST','start','lead','before'),
                       ('b','s','lead','shelter','staff','TEST','start','lead','before');
            INSERT INTO verifyd_safety_broadcast_recipients(alert_id,recipient_id,role_kind)
                SELECT alert_id,identity_id,
                 CASE identity_id WHEN 'deputy' THEN 'admin' WHEN 'teacher' THEN 'staff' ELSE 'response' END
                FROM verifyd_safety_broadcasts CROSS JOIN verifyd_safety_training_members
                WHERE identity_id<>'lead';
        """)
        self.audit = Mock()
        self.push = Mock(side_effect=AssertionError("No notifications permitted"))
        spec = importlib.util.spec_from_file_location("broadcast_fixture", ROOT / "trust_voice_school_broadcasts.py")
        b = self.b = importlib.util.module_from_spec(spec)
        self.enterContext(patch.dict(sys.modules, {spec.name:b}))
        with patch.dict(sys.modules, {
            "database": NS(get_db=lambda: db),
            "trust_voice_school_safety_training": NS(_actor=lambda user: {"id":user}, _audit=self.audit),
            "trust_voice_school_safety_consents": NS(_school_accepted=lambda *_:True, POLICY_VERSION="test"),
            "trust_voice_school_principal_alerts": NS(_schema=None, _auto_ready=lambda *_:True, _readiness=None),
            "trust_voice_push": NS(notify_identity_push=self.push),
            "safety_attention_policy": NS(attention_schools=lambda:set(), attention_enabled=None),
            "safety_delivery_logging": NS(delivery_logger=Mock()),
        }):
            spec.loader.exec_module(b)
        b.schema = Mock()
        b.enabled = b.extensions_enabled = b.acknowledged = lambda *_: True
        self.readiness_details = b.readiness_details
        b.classrooms = b.backup_settings = b.readiness_details = Mock(return_value=None)
        app = FastAPI()
        app.include_router(b.router)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        self.addCleanup(self.push.assert_not_called)
        self.payload = dict(confirmed=True, lead_unavailable=True,
                            takeover_version=self.snapshot("alt")["takeover_version"])

    def snapshot(self, user, alert="a"):
        response = self.client.get(BASE, headers={"Authorization":user})
        self.assertEqual(response.status_code, 200, response.text)
        return next(x for x in response.json()["alerts"] if x["alert_id"] == alert)

    def take(self, user="alt", alert="a", path=BASE, **changes):
        return self.client.post(f"{path}/{alert}/coordination/takeover",
            headers={"Authorization":user}, json={**self.payload, **changes})

    def test_live_incidents_stay_visible_ahead_of_newer_all_clears(self):
        self.db.execute("UPDATE verifyd_safety_broadcasts SET created_at=datetime('now', '-1 hour')")
        self.db.executemany("""
            INSERT INTO verifyd_safety_broadcasts
                (alert_id, school_id, sender_id, category, audience, instructions, created_at)
            VALUES (?, 's', 'lead', 'all_clear', 'staff', 'TEST', datetime('now'))
            """, [(f'clear-{i}',) for i in range(50)])
        self.db.execute("""
            INSERT INTO verifyd_safety_broadcast_recipients(alert_id, recipient_id, role_kind)
            SELECT alert_id, 'teacher', 'staff' FROM verifyd_safety_broadcasts WHERE category='all_clear'
            """)
        for user in ("lead", "teacher"):
            with self.subTest(user=user):
                response = self.client.get(BASE, headers={"Authorization":user})
                self.assertEqual(response.status_code, 200, response.text)
                items = response.json()["alerts"]
                self.assertEqual(len(items), 50)
                self.assertEqual({item["alert_id"] for item in items[:2]}, {"a", "b"})
                self.assertTrue(all(item["category"] == "all_clear" for item in items[2:]))

    def test_verified_backup_count_does_not_change_existing_send_or_clear_gate(self):
        self.db.executescript("""
            CREATE TABLE verifyd_safety_school_applications(school_id,status,reviewed_by);
            CREATE TABLE verifyd_safety_live_school_activation(school_id,active);
            CREATE TABLE verifyd_safety_staff_operational_ack(school_id,principal_id,policy_version,revoked_at);
            INSERT INTO verifyd_safety_school_applications VALUES('s','approved','reviewed');
            INSERT INTO verifyd_safety_staff_operational_ack
                VALUES ('s','lead','2026-12-01.staff-operational.v1',NULL);
        """)
        spec = importlib.util.spec_from_file_location("readiness_fixture", ROOT / "trust_voice_school_principal_alerts.py")
        principal = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {
            spec.name:principal,
            "database": NS(get_db=lambda:self.db),
            "trust_voice_school_safety_training": NS(_actor=None, _audit=None,
                _school_response_authorized=None, _school_response_recipients=None),
            "trust_voice_school_safety_registration": NS(_application_schema=None),
            "trust_voice_school_incident_chat": NS(_live_allowed_in_cursor=None),
            "trust_voice_school_safety_consents": NS(_school_accepted=lambda *_:True),
            "trust_voice_push": NS(notify_identity_push=self.push, _enabled=lambda:True, _configured=lambda:True),
            "safety_attention_policy": NS(attention_schools=lambda:set(), attention_enabled=None),
        }):
            spec.loader.exec_module(principal)
            principal._automatic_enabled = lambda:True
            self.b._readiness = principal._readiness
            self.b.readiness_details = self.readiness_details
            self.b._auto_ready = principal._auto_ready
            cur = self.db.cursor()
            for verified in (True, False, True):
                self.db.execute("UPDATE verifyd_identities SET email_verified=? WHERE id='deputy'", (verified,))
                with self.subTest(verified=verified):
                    status = principal._readiness(cur,"s")
                    self.assertEqual(status["accepted_backups"], 1)
                    self.assertEqual(status["verified_backups"], int(verified))
                    self.assertTrue(principal._auto_ready(cur,"s"))
                    summary = self.client.get(BASE, headers={"Authorization":"lead"}).json()
                    self.assertTrue(summary["send_enabled"])
                    self.assertEqual(summary["readiness"]["accepted_administrators"], int(verified))
                    self.assertEqual(summary["readiness"]["warnings"], [] if verified else ["no_verified_administrator"])
                    response = self.client.get(BASE, headers={"Authorization":"deputy"})
                    self.assertEqual(response.status_code, 200 if verified else 403)

    def test_selected_backup_only_for_chosen_incident(self):
        before = self.snapshot("alt","b")
        self.assertEqual(self.take().json(), dict(ok=True, coordination_accepted=True, notifications_sent=False))
        self.assertEqual(self.snapshot("lead")["coordinator_handle"], "alt")
        updated = self.snapshot("alt")
        self.assertTrue(updated["my_coordination"])
        self.assertNotIn("takeover_version", updated)
        self.assertIsNone(updated["my_acknowledged_at"])
        self.assertIsNone(updated["closed_at"])
        self.assertEqual(before, self.snapshot("alt","b"))
        self.audit.assert_called_once()
        self.assertEqual(self.audit.call_args.args[1:], ("s","alt","broadcast_unavailable_lead_taken_over","a"))

    def test_competing_backup_and_repeated_request_cannot_overwrite(self):
        version = self.snapshot("deputy")["takeover_version"]
        self.assertEqual(self.take(user="deputy", takeover_version=version).status_code, 200)
        self.assertEqual(self.take().status_code, 409)
        self.assertEqual(self.take(user="deputy", takeover_version=version).status_code, 409)
        self.assertEqual(self.snapshot("lead")["coordinator_handle"], "deputy")
        self.audit.assert_called_once()

    def test_version_bound_to_school_incident_caller_and_assignment(self):
        self.assertEqual(self.take(alert="b").status_code, 409)
        self.assertEqual(self.take(user="deputy").status_code, 409)
        self.assertEqual(self.take(path=BASE.replace("/s/", "/elsewhere/")).status_code, 403)
        self.db.execute("UPDATE verifyd_safety_broadcasts SET coordinator_accepted_at='again'")
        self.assertEqual(self.take().status_code, 409)
        self.audit.assert_not_called()

    def test_explicit_confirmations_required(self):
        for changes in ({"confirmed":False},{"lead_unavailable":False},{"confirmed":1},
                        {"lead_unavailable":"true"},{"takeover_version":None}):
            self.assertEqual(self.take(**changes).status_code, 422)
        self.assertEqual(self.client.post(BASE+"/a/coordination/takeover",
            headers={"Authorization":"alt"},json={"confirmed":True}).status_code,422)
        self.audit.assert_not_called()

    def test_no_implicit_replacement_or_unauthorized_view(self):
        for user in ("teacher","lead","other"):
            self.assertNotIn("takeover_version", self.snapshot(user))
            self.assertEqual(self.take(user=user).status_code, 403)
        r = self.client.post(BASE+"/a/coordination", headers={"Authorization":"alt"},json={"confirmed":True})
        self.assertEqual(r.status_code, 409)
        self.assertEqual(self.snapshot("alt")["coordinator_handle"], "lead")
        self.audit.assert_not_called()

    def test_policy_and_assignment_rechecked(self):
        for sql in (
            "UPDATE verifyd_safety_broadcast_response_policies SET enabled=0",
            "DELETE FROM verifyd_safety_broadcast_response_policies",
            "UPDATE verifyd_safety_broadcast_response_policies SET responder_ids='[]'",
            "UPDATE verifyd_safety_broadcast_recipients SET revoked_at='revoked'",
            "UPDATE verifyd_safety_broadcast_recipients SET role_kind='staff'",
            "DELETE FROM verifyd_safety_broadcast_recipients"):
            with self.subTest(sql=sql):
                self.db.execute("BEGIN")
                self.db.execute(sql)
                self.assertEqual(self.take().status_code, 403)  # Transaction rolls back on denial
        self.audit.assert_not_called()

    def test_actor_eligibility_rechecked(self):
        for sql in ("UPDATE verifyd_identities SET email_verified=0",
                    "UPDATE verifyd_identities SET status='inactive' WHERE id='alt'",
                    "UPDATE verifyd_safety_training_members SET response_accepted_at=NULL"):
            with self.subTest(sql=sql):
                self.db.execute(sql)
                self.assertEqual(self.take().status_code, 403)
        self.audit.assert_not_called()

    def test_no_takeover_after_lead_release_or_incident_change(self):
        for sql in ("UPDATE verifyd_safety_broadcasts SET coordinator_id=NULL,coordinator_accepted_at=NULL",
                    "UPDATE verifyd_safety_broadcasts SET closed_at='closed'",
                    "UPDATE verifyd_safety_broadcasts SET category='all_clear'",
                    "UPDATE verifyd_identities SET status='inactive' WHERE id='lead'"):
            with self.subTest(sql=sql):
                self.db.execute(sql)
                self.assertEqual(self.take().status_code, 409)
        self.audit.assert_not_called()

    def test_server_gate_and_extensions_required(self):
        for name in ("enabled","extensions_enabled","acknowledged"):
            with patch.object(self.b, name, return_value=False):
                self.assertEqual(self.take().status_code, 409)
        self.audit.assert_not_called()

    def test_audit_failure_rolls_back_assignment(self):
        self.audit.side_effect = RuntimeError("mock audit unavailable")
        with self.assertRaisesRegex(RuntimeError,"mock audit unavailable"):
            self.take()
        self.assertEqual(self.snapshot("alt")["coordinator_handle"],"lead")


if __name__ == "__main__":
    unittest.main()
