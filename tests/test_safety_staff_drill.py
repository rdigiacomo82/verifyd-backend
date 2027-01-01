"""Staff-only drill using fictional membership and an in-memory incident store.

Run real Safety handlers and receipt SQL. No network or dispatch. This single-
connection test does not model Postgres locks or establish device delivery.
"""
import importlib.util
import json
from pathlib import Path
import re
import sqlite3
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from fastapi import BackgroundTasks, HTTPException

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class Cursor(sqlite3.Cursor):
    def execute(self, sql, args=()):
        if "pg_advisory_xact_lock" in sql:
            return super().execute("SELECT 1")
        if "FROM unnest(" in sql:
            event, people, kinds = args
            return self.executemany("INSERT INTO verifyd_safety_broadcast_recipients"
                "(alert_id,recipient_id,role_kind) VALUES(?,?,?)",
                [(event, person, kind) for person, kind in zip(people, kinds)])
        sql = re.sub(r" FOR UPDATE( OF a(,r)?)?", "", sql)
        sql = sql.replace("NOW() - INTERVAL '24 hours'", "datetime('now','-24 hours')")
        return super().execute(sql.replace("%s","?").replace("NOW()", "datetime('now')"),args)


class DB(sqlite3.Connection):
    def cursor(self):
        return super().cursor(factory=Cursor)


class StaffDrill(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:", factory=DB)
        self.addCleanup(self.db.close)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
        CREATE TABLE verifyd_safety_broadcasts(
          alert_id TEXT PRIMARY KEY,school_id,sender_id,client_id,audience,category,
          instructions,grade_label,class_label,attention_repeat,coordinator_id,
          coordinator_accepted_at,closed_at,closed_by,district_origin_id,parent_alert_id UNIQUE,
          UNIQUE(school_id,sender_id,client_id));
        CREATE TABLE verifyd_safety_broadcast_recipients(
          alert_id,recipient_id,role_kind,provider_accepted_at,acknowledged_at,revoked_at,
          PRIMARY KEY(alert_id,recipient_id));
        CREATE TABLE verifyd_safety_training_members(school_id,identity_id,role,response_accepted_at);
        CREATE TABLE verifyd_identities(id,status,email_verified);
        CREATE TABLE verifyd_safety_school_admin_delegations(school_id,identity_id,accepted_at,revoked_at);
        INSERT INTO verifyd_identities VALUES('lead','active',1), ('backup','active',1);
        INSERT INTO verifyd_safety_training_members VALUES('s','lead','principal',NULL),
          ('s','backup','responder','accepted');
        """)
        self.roles = dict(lead="admin", backup="response", one="staff", two="staff",
                          student="student", parent="guardian")
        actor = lambda who: {"id":who}
        self.audit = Mock()
        self.enterContext(patch.dict(sys.modules, {
            "database":NS(get_db=lambda:self.db),
            "trust_voice_school_safety_training":NS(_actor=actor,_audit=self.audit),
            "trust_voice_school_safety_consents":NS(_school_accepted=None,POLICY_VERSION="test"),
            "trust_voice_school_principal_alerts":NS(_schema=None,_auto_ready=None,
                _readiness=lambda *_:dict(approved=True,suspended=False)),
            "trust_voice_push":NS(notify_identity_push=Mock(side_effect=AssertionError("no push"))),
            "safety_attention_policy":NS(attention_schools=lambda:set(),attention_enabled=lambda *_:False),
            "safety_delivery_logging":NS(delivery_logger=Mock()),
        }))
        self.b = b = load("trust_voice_school_broadcasts")
        self.reach = load("trust_voice_safety_reach")
        b.schema = Mock()
        b.enabled = b.extensions_enabled = b.gate = lambda *_:True
        b.role = lambda c,school,actor:(self.roles[actor], actor=="lead")
        b.roster = lambda c,school,actor,audience,*args:[
            {"identity_id":who,"kind":kind} for who,kind in self.roles.items()
            if who != actor and kind in b.AUDIENCES[audience]]
        self.tasks = BackgroundTasks()  # collected, never executed
        self.confirm = b.Confirm(confirmed=True)
        self.a = self.send("shelter")
        self.other = self.send("fire")

    def send(self,category):
        body = self.b.Send(client_id=uuid4(), audience="staff", category=category,
                           instructions="TEST staff exercise", hold_confirmed=True)
        return self.b.send("s",body,self.tasks,"lead")["alert_id"]

    def roster(self,event):
        return {r[0] for r in self.db.execute("SELECT recipient_id FROM verifyd_safety_broadcast_recipients WHERE alert_id=?",(event,))}

    def status(self,event):
        return json.loads(self.reach.reach("s",event,"lead").body)

    def clear(self,event,request_id=None,who="lead"):
        body = self.b.AllClear(client_id=request_id or uuid4(),instructions="TEST ended",hold_confirmed=True)
        return self.b.all_clear("s",event,body,self.tasks,who)

    def test_staff_receipt_handoff_and_two_independent_incidents(self):
        b = self.b
        self.assertEqual(self.roster(self.a),{"backup","one","two"})
        b.ack_for("s","backup",self.a)
        b.ack_for("s","backup",self.a)
        self.db.execute("UPDATE verifyd_safety_broadcast_recipients SET provider_accepted_at='accepted' WHERE alert_id=? AND recipient_id='one'",(self.a,))
        status = self.status(self.a)
        self.assertEqual(status["awaiting_acknowledgment"],2)
        self.assertEqual(status["accepted_awaiting_acknowledgment"],1)
        self.assertEqual(status["delivery_unknown"],1)
        self.assertIsNone(status["confirmed_safe"])
        b.coordinate("s",self.a,self.confirm,"lead")
        with self.assertRaises(HTTPException) as blocked:
            b.coordinate("s",self.a,self.confirm,"backup")
        self.assertEqual(blocked.exception.status_code,409)
        b.release_coordination("s",self.a,self.confirm,"lead")
        b.coordinate("s",self.a,self.confirm,"backup")
        self.assertEqual(self.db.execute("SELECT coordinator_id FROM verifyd_safety_broadcasts WHERE alert_id=?",(self.a,)).fetchone()[0],"backup")
        before = self.status(self.other)
        key = uuid4()
        result = self.clear(self.a,key)
        self.assertFalse(result["device_delivery_confirmed"])
        self.assertTrue(self.clear(self.a,key)["duplicate"])
        self.assertEqual(len(self.tasks.tasks),3)
        self.assertTrue(self.status(self.a)["closed"])
        self.assertEqual(self.status(self.a)["follow_up"],0)
        self.assertEqual(self.status(result["alert_id"])["awaiting_acknowledgment"],3)
        self.assertEqual(self.status(self.other),before)
        self.assertFalse(self.status(self.other)["closed"])
        self.assertEqual(before["awaiting_acknowledgment"],3)

    def test_inactive_lead_can_be_replaced_without_release(self):
        self.b.coordinate("s",self.a,self.confirm,"lead")
        self.db.execute("UPDATE verifyd_identities SET status='inactive' WHERE id='lead'")
        self.assertTrue(self.b.coordinate("s",self.a,self.confirm,"backup")["coordination_accepted"])

    def test_all_clear_does_not_expand_or_keep_revoked_recipients(self):
        self.roles["new"] = "staff"
        self.db.execute("UPDATE verifyd_safety_broadcast_recipients SET revoked_at='revoked' WHERE alert_id=? AND recipient_id='one'",(self.a,))
        self.assertEqual(self.roster(self.clear(self.a)["alert_id"]),{"backup","two"})

    def test_staff_cannot_close_or_take_command(self):
        with self.assertRaises(HTTPException) as denied:
            self.clear(self.a,who="one")
        self.assertEqual(denied.exception.status_code,403)
        with self.assertRaises(HTTPException) as denied:
            self.b.coordinate("s",self.a,self.confirm,"one")
        self.assertEqual(denied.exception.status_code,403)
        self.assertFalse(self.status(self.a)["closed"])

    def test_previous_all_clear_key_cannot_be_reused_for_second_incident(self):
        key = uuid4()
        self.clear(self.a,key)
        with self.assertRaises(HTTPException) as denied:
            self.clear(self.other,key)
        self.assertEqual(denied.exception.status_code,409)
        self.assertEqual(denied.exception.detail["error"],"broadcast_id_conflict")
        self.assertFalse(self.status(self.other)["closed"])
        self.assertEqual(len(self.tasks.tasks),3)

    def test_close_without_all_clear_creates_no_notice(self):
        result = self.b.close("s",self.a,self.confirm,"lead")
        self.assertFalse(result["all_clear_broadcast"])
        self.assertEqual(len(self.tasks.tasks),2)
        self.assertFalse(self.status(self.other)["closed"])


if __name__ == "__main__":
    unittest.main()
