"""Synthetic follow-up tests exercising the live role predicate and route in memory."""
import importlib.util
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient


def load(name):
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(name, root / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class Cursor(sqlite3.Cursor):
    def execute(self, sql, args=()):
        return super().execute(sql.replace("%s", "?"), args)


class Fixture(sqlite3.Connection):
    def cursor(self):
        return super().cursor(factory=Cursor)


def actor(header):
    if not header or not header.startswith("Bearer "):
        raise HTTPException(401)
    return {"id": header[7:]}


class StaffFollowUp(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:", factory=Fixture, check_same_thread=False, isolation_level=None)
        self.addCleanup(self.db.close)
        self.db.row_factory = lambda cur, row: dict(zip((c[0] for c in cur.description), row))
        self.db.executescript("""
            CREATE TABLE verifyd_safety_broadcasts(
                alert_id PRIMARY KEY,school_id,category,closed_at,parent_alert_id,sender_id,coordinator_id);
            CREATE TABLE verifyd_safety_broadcast_recipients(
                alert_id,recipient_id,role_kind,acknowledged_at,revoked_at,provider_accepted_at,
                PRIMARY KEY(alert_id,recipient_id));
            CREATE TABLE verifyd_identities(id PRIMARY KEY,status,email_verified,handle,display_name);
            CREATE TABLE verifyd_safety_training_members(
                school_id,identity_id,role,response_accepted_at,staff_accepted_at,
                PRIMARY KEY(school_id,identity_id));
            CREATE TABLE verifyd_safety_school_admin_delegations(
                school_id,identity_id,accepted_at,revoked_at);
            CREATE TABLE verifyd_safety_training_guardians(school_id,guardian_id,child_id);
            CREATE TABLE verifyd_safety_training_signoffs(
                school_id,actor_id,subject_id,kind,policy_version,revoked_at);
            CREATE TABLE verifyd_safety_broadcast_authorizations(
                school_id,principal_id,policy_version,revoked_at);

            INSERT INTO verifyd_safety_broadcasts VALUES
                ('A','school','shelter',NULL,NULL,'principal','lead'),
                ('B','school','fire',NULL,NULL,'principal','backup'),
                ('C','school','medical','closed',NULL,'principal','lead'),
                ('D','school','all_clear',NULL,'C','principal',NULL),
                ('E','other','shelter',NULL,NULL,'principal','lead');
            INSERT INTO verifyd_safety_school_admin_delegations VALUES
                ('school','delegate','ok',NULL);
            INSERT INTO verifyd_safety_training_members VALUES
                ('school','principal','principal',NULL,NULL),
                ('school','delegate','responder',NULL,NULL),
                ('school','lead','responder',1,NULL),
                ('school','backup','responder',1,NULL),
                ('school','one','responder',NULL,1),
                ('school','two','responder',NULL,1),
                ('school','three','responder',NULL,1),
                ('school','late','responder',NULL,1),
                ('school','student','student',NULL,NULL),
                ('school','parent','guardian',NULL,NULL),
                ('other','foreign','responder',NULL,1);
            INSERT INTO verifyd_identities
                SELECT identity_id,'active',1,'test_'||identity_id,NULL
                FROM verifyd_safety_training_members;
            UPDATE verifyd_identities SET display_name='Test One' WHERE id='one';
            INSERT INTO verifyd_safety_training_guardians VALUES ('school','parent','student');
            INSERT INTO verifyd_safety_training_signoffs VALUES
                ('school','student','student','student','version',NULL),
                ('school','parent','student','guardian','version',NULL);
            INSERT INTO verifyd_safety_broadcast_recipients VALUES
                ('A','one','staff',NULL,NULL,'accepted'),
                ('A','two','staff',NULL,NULL,NULL),
                ('A','three','staff',NULL,'revoked',NULL),
                ('A','lead','response','ack',NULL,NULL),
                ('A','backup','response','ack',NULL,NULL),
                ('A','delegate','admin','ack',NULL,NULL),
                ('A','student','student',NULL,NULL,NULL),
                ('A','parent','guardian',NULL,NULL,NULL),
                ('A','foreign','staff',NULL,NULL,NULL),
                ('B','one','staff','ack',NULL,NULL),
                ('B','backup','response',NULL,NULL,NULL),
                ('B','delegate','admin',NULL,NULL,NULL),
                ('C','two','staff',NULL,NULL,NULL),
                ('D','three','staff',NULL,NULL,NULL),
                ('E','foreign','staff',NULL,NULL,NULL);
        """)
        self.audit = Mock()
        self.push = Mock(side_effect=AssertionError("dispatch forbidden"))
        self.ready = Mock(return_value=True)
        self.signoff = Mock(return_value=True)
        self.enterContext(patch.dict(sys.modules, {
            "database": NS(get_db=lambda: self.db),
            "trust_voice_school_safety_training": NS(_actor=actor, _audit=self.audit),
            "trust_voice_school_safety_consents": NS(_school_accepted=self.signoff, POLICY_VERSION="version"),
            "trust_voice_school_principal_alerts": NS(_schema=None, _auto_ready=self.ready, _readiness=None),
            "safety_delivery_logging": NS(delivery_logger=Mock()),
            "safety_attention_policy": NS(attention_schools=lambda: set(), attention_enabled=lambda *_: False),
            "trust_voice_push": NS(notify_identity_push=self.push),
        }))
        self.b = load("trust_voice_school_broadcasts")
        self.b.enabled = Mock(return_value=True)
        self.b.extensions_enabled = Mock(return_value=True)
        self.db.execute("INSERT INTO verifyd_safety_broadcast_authorizations VALUES('school','principal',?,NULL)",
                        (self.b.VERSION,))
        self.db.commit()
        app = FastAPI()
        app.include_router(load("trust_voice_safety_reach").router)
        self.client = self.enterContext(TestClient(app))

    def tearDown(self):
        self.push.assert_not_called()

    def get(self, who="principal", incident="A", school="school", method="GET"):
        path = f"/trust-voice/school-safety/schools/{school}/broadcasts/{incident}/staff-follow-up"
        return self.client.request(method, path, headers={"Authorization": "Bearer " + who} if who else {})

    def test_two_outstanding_no_households_contact_fields_or_status_inferences(self):
        response = self.get()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"ok": True, "count": 2, "staff": [
            {"handle": "test_one", "display_name": "Test One"},
            {"handle": "test_two", "display_name": None}]})
        self.assertIn("no-store", response.headers["cache-control"])
        self.assertIn("Authorization", response.headers["vary"])
        self.assertEqual(self.audit.call_args.args[1:],
                         ("school", "principal", "broadcast_staff_follow_up_viewed", "A"))

    def test_handoff_immediately_removes_old_response_lead(self):
        self.assertEqual(self.get("lead").status_code, 200)
        self.assertEqual(self.get("backup").status_code, 404)
        self.db.execute("UPDATE verifyd_safety_broadcasts SET coordinator_id='backup' WHERE alert_id='A'")
        self.assertEqual(self.get("lead").status_code, 404)
        self.assertEqual(self.get("backup").status_code, 200)
        self.db.execute("UPDATE verifyd_safety_broadcasts SET coordinator_id=NULL WHERE alert_id='A'")
        self.assertEqual(self.get("backup").status_code, 404)
        self.assertEqual(self.get("principal").status_code, 200)

    def test_revoked_lead_or_admin_cannot_load(self):
        self.assertEqual(self.get("delegate").status_code, 200)
        self.db.execute("UPDATE verifyd_safety_school_admin_delegations SET revoked_at='revoked'")
        self.db.execute("UPDATE verifyd_safety_broadcast_recipients SET revoked_at='revoked' WHERE recipient_id='lead'")
        self.assertEqual(self.get("delegate").status_code, 403)
        self.assertEqual(self.get("lead").status_code, 404)
        self.assertEqual(self.get("principal", "B").json()["staff"], [{"handle": "test_backup", "display_name": None}])

    def test_mixed_roles_unauthorized_or_unsigned_never_return_names(self):
        for who in ("one", "parent", "student", "foreign", "unknown"):
            self.assertEqual(self.get(who).status_code, 403)
        self.assertEqual(self.get(None).status_code, 401)
        self.assertEqual(self.get(method="POST").status_code, 405)
        self.audit.assert_not_called()

    def test_closed_all_clear_wrong_school_and_missing_are_indistinguishable(self):
        for incident in ("C", "D", "E", "unknown"):
            response = self.get(incident=incident)
            self.assertEqual(response.status_code, 404)
            self.assertEqual(response.json(), {"detail": {"error": "broadcast_not_found"}})
        self.assertEqual(self.get(school="other").status_code, 403)
        self.audit.assert_not_called()

    def test_changes_are_isolated_to_correct_live_incident(self):
        other = self.get(incident="B").json()
        self.assertEqual([s["handle"] for s in other["staff"]], ["test_backup", "test_delegate"])
        self.db.execute("UPDATE verifyd_safety_broadcast_recipients SET acknowledged_at=1 WHERE alert_id='A'")
        self.assertEqual(self.get().json(), {"ok": True, "staff": [], "count": 0})
        self.assertEqual(self.get(incident="B").json(), other)

    def test_no_stale_staff_after_role_change_or_disabled_account(self):
        self.db.execute("UPDATE verifyd_safety_training_members SET response_accepted_at=1 WHERE identity_id='one'")
        self.db.execute("UPDATE verifyd_identities SET status='inactive' WHERE id='two'")
        self.assertEqual(self.get().json()["count"], 0)
        self.db.execute("UPDATE verifyd_safety_training_members SET role='student' WHERE identity_id='one'")
        self.db.execute("UPDATE verifyd_identities SET status='active',email_verified=0 WHERE id='two'")
        self.assertEqual(self.get().json()["count"], 0)

    def test_ineligible_school_or_revoked_authorization_fails_closed(self):
        self.b.enabled.return_value = False
        self.assertEqual(self.get().status_code, 503)
        self.b.enabled.return_value = True
        self.signoff.return_value = False
        self.assertEqual(self.get().status_code, 403)
        self.signoff.return_value = True
        self.ready.return_value = False
        self.assertEqual(self.get().status_code, 403)
        self.ready.return_value = True
        self.db.execute("UPDATE verifyd_safety_broadcast_authorizations SET revoked_at=1")
        self.assertEqual(self.get().status_code, 403)
        self.audit.assert_not_called()

    def test_no_response_assignment_or_disabled_extension(self):
        self.b.extensions_enabled.return_value = False
        self.assertEqual(self.get("lead").status_code, 403)
        self.b.extensions_enabled.return_value = True
        self.db.execute("DELETE FROM verifyd_safety_broadcast_recipients WHERE recipient_id='lead'")
        self.assertEqual(self.get("lead").status_code, 404)
        self.audit.assert_not_called()

    def test_missing_handle_does_not_claim_everyone_is_accounted_for(self):
        self.db.execute("UPDATE verifyd_identities SET handle=NULL WHERE id='two'")
        self.assertEqual(self.get().status_code, 409)
        self.audit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
