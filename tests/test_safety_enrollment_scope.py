"""Exercise the actual enrollment query using an isolated, in-memory roster."""
import importlib.util
import sqlite3
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


class EnrollmentScope(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE verifyd_safety_training_schools (school_id,school_name);
            CREATE TABLE verifyd_safety_training_members (school_id,identity_id,role);
            CREATE TABLE verifyd_identities (id,handle,display_name,status);
            CREATE TABLE verifyd_safety_training_guardians (school_id,child_id,guardian_id);
            CREATE TABLE verifyd_safety_training_signoffs
                (school_id,actor_id,subject_id,kind,policy_version,revoked_at);
            CREATE TABLE verifyd_safety_training_contacts (school_id,student_id,primary_id,backup_id);
            INSERT INTO verifyd_safety_training_schools VALUES ('a','A'), ('b','B');
            INSERT INTO verifyd_safety_training_members VALUES ('a','child','student'), ('b','child','responder');
            INSERT INTO verifyd_identities VALUES ('child','studentHandle','Student','active');
            INSERT INTO verifyd_safety_training_contacts VALUES ('a','child','z','a');
        """)
        self.reads = 0
        self.checked = []
        self.in_use = False

        @contextmanager
        def connection():
            self.assertFalse(self.in_use)
            self.in_use = True
            try:
                yield SimpleNamespace(cursor=lambda: self)
            finally:
                self.in_use = False

        def blocked(child, adult):
            self.assertFalse(self.in_use, "block checks must not nest pooled connections")
            self.assertEqual(child, "child")
            self.checked.append(adult)
            return adult == "blocked"

        stub = SimpleNamespace
        modules = patch.dict(sys.modules, {
            "database": stub(get_db=connection),
            "trust_voice_messages": stub(_identity_from_bearer=None),
            "trust_voice_signaling": stub(_identity_by_handle=None, _normalize_handle=None),
            "trust_voice_permissions": stub(trust_circle_contains=None),
            "trust_voice_blocking": stub(identities_blocked=blocked),
            "trust_voice_school_safety_consents": stub(_consent_schema=lambda: None, POLICY_VERSION="now"),
        })
        modules.start()
        self.addCleanup(modules.stop)
        path = Path(__file__).resolve().parents[1] / "trust_voice_school_safety_training.py"
        spec = importlib.util.spec_from_file_location("isolated_training", path)
        self.training = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.training)
        self.training._actor = lambda _: {"id": "child"}
        self.training._schema = lambda: None

    def execute(self, query, params):
        self.reads += 1
        self.current = self.db.execute(query.replace("%s", "?"), params)

    def fetchall(self):
        return self.current.fetchall()

    def fetchone(self):
        return self.current.fetchone()

    def add(self, adult, *, child="child", link_school="a", role="guardian",
            status="active", policy="now", revoked=None, kind="guardian", subject="child"):
        self.db.execute("INSERT INTO verifyd_identities VALUES (?,?,?,?)", (adult, adult, adult, status))
        self.db.execute("INSERT INTO verifyd_safety_training_members VALUES ('a',?,?)", (adult, role))
        self.db.execute("INSERT INTO verifyd_safety_training_guardians VALUES (?,?,?)", (link_school, child, adult))
        self.db.execute("INSERT INTO verifyd_safety_training_signoffs VALUES ('a',?,?,?,?,?)",
                        (adult, subject, kind, policy, revoked))

    def test_scope_and_policy(self):
        self.add("z")
        self.add("blocked")
        self.add("a")
        self.add("inactive", status="disabled")
        self.add("staff", role="responder")
        self.add("other-school", link_school="b")
        self.add("wrong-subject", subject="sibling")
        self.add("expired", policy="old")
        self.add("revoked", revoked="yesterday")
        self.add("wrong-kind", kind="school")
        result = self.training.enrollment("synthetic")
        school, staff = result["schools"]
        self.assertEqual(result["current_user_handle"], "studentHandle")
        self.assertEqual([p["identity_id"] for p in school["eligible_contacts"]], ["a", "z"])
        self.assertEqual(school["contacts"], {"primary_id": "z", "backup_id": "a"})
        self.assertNotIn("eligible_contacts", staff)
        self.assertEqual(self.checked, ["a", "blocked", "z"])

    def test_unrelated_guardians_do_not_increase_work(self):
        self.add("guardian")
        before = self.training.enrollment("synthetic")
        reads = self.reads
        self.reads = 0
        self.checked.clear()
        for i in range(250):
            self.add(f"unrelated-{i}", child="other", subject="other")
        self.assertEqual(self.training.enrollment("synthetic"), before)
        self.assertEqual(self.reads, reads)
        self.assertEqual(self.checked, ["guardian"])


if __name__ == "__main__":
    unittest.main()
