"""Synthetic roster and guardian workflows. No account, database service or email provider."""
import importlib.util
from contextlib import nullcontext
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace as ns
import unittest
from unittest.mock import Mock, patch

from fastapi import HTTPException

ROOT = Path(__file__).resolve().parents[1]


def load_module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


with patch.dict(sys.modules, {
    "database": ns(get_db=None, is_valid_email=lambda value: value.endswith("@example.invalid")),
    "emailer": ns(_send=None, FROM_NAME="School", FROM_ADDRESS="audit@example.invalid"),
    "trust_voice_school_enrollment_access": ns(in_enrollment_scope=None),
    "trust_voice_identity": ns(_validate_handle=None),
    "trust_voice_school_safety_training": ns(_actor=lambda _: {"id": "principal"}, _audit=Mock()),
    "trust_voice_school_safety_registration": ns(_application_schema=None, _school_admin=Mock()),
    "trust_voice_school_safety_consents": ns(_school_accepted=None),
    "trust_voice_school_family_onboarding": ns(_schema=None),
    "psycopg2.errors": ns(ForeignKeyViolation=sqlite3.IntegrityError),
}):
    roster = load_module("trust_voice_school_managed_roster")
    activation = load_module("trust_voice_school_child_activation")


class Cursor(sqlite3.Cursor):
    """Adapt placeholders and row-lock syntax only. Test against real in-memory rows."""
    def execute(self, sql, params=()):
        return super().execute(sql.replace("%s", "?").replace(" FOR UPDATE", ""), params)


class Connection(sqlite3.Connection):
    def cursor(self):
        return super().cursor(factory=Cursor)


class ManagedRosterFlow(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:", factory=Connection)
        self.addCleanup(self.db.close)
        self.db.row_factory = sqlite3.Row
        self.db.create_function("NOW", 0, lambda: "2027-01-01")
        self.db.executescript("""
            PRAGMA foreign_keys=ON;
            CREATE TABLE verifyd_safety_managed_roster_settings(school_id,school_code,handle_style);
            INSERT INTO verifyd_safety_managed_roster_settings VALUES ('one','ONE','code');
            CREATE TABLE verifyd_safety_managed_students(
                school_id,local_ref,student_identity_id,enrollment_status,PRIMARY KEY(school_id,local_ref));
            CREATE TABLE verifyd_safety_managed_student_contacts(
                school_id,local_ref,student_email,student_phone,primary_guardian_email,primary_guardian_phone,
                backup_guardian_email,backup_guardian_phone,last_recorded_by,updated_at,
                PRIMARY KEY(school_id,local_ref),
                FOREIGN KEY(school_id,local_ref) REFERENCES verifyd_safety_managed_students(school_id,local_ref));
            CREATE TABLE protected_evidence(school_id,local_ref,
                FOREIGN KEY(school_id,local_ref) REFERENCES verifyd_safety_managed_students(school_id,local_ref));
            INSERT INTO verifyd_safety_managed_students VALUES
                ('one','ABC',NULL,'staged'),('one','DEF','student','school_approved'),('two','ABC',NULL,'staged');
            INSERT INTO verifyd_safety_managed_student_contacts VALUES
                ('one','ABC','child@example.invalid','2125550100','adult@example.invalid','2125550101',
                 'backup@example.invalid','2125550102','principal',NULL);
        """)
        patches = patch.multiple(roster, get_db=lambda: self.db, _schema=Mock(), _require_enrollment_enabled=Mock())
        patches.start()
        self.addCleanup(patches.stop)

    def contacts(self):
        return dict(self.db.execute("SELECT * FROM verifyd_safety_managed_student_contacts "
                                    "WHERE school_id='one' AND local_ref='ABC'").fetchone())

    def change(self, **fields):
        return roster.update_school_student_contact_fields(
            "one", "abc", roster.SchoolStudentContacts(**fields), "principal")

    def test_single_edit_keeps_other_contacts(self):
        expected = self.contacts()
        result = self.change(primary_guardian_email=" New@Example.Invalid ")
        expected["primary_guardian_email"] = "new@example.invalid"
        actual = self.contacts()
        for field in roster.SchoolStudentContacts.model_fields:
            self.assertEqual(actual[field], expected[field], field)
        self.assertFalse(result["verified_guardian_relationship"])
        self.assertFalse(result["email_or_sms_sent"])

    def test_explicit_clear_only_clears_selected_contact(self):
        self.change(student_phone="")
        self.assertEqual(self.contacts()["student_phone"], "")
        self.assertEqual(self.contacts()["primary_guardian_phone"], "2125550101")

    def test_empty_edit_preserves_all_contacts(self):
        before = self.contacts()
        with self.assertRaises(HTTPException) as error:
            self.change()
        self.assertEqual(error.exception.status_code, 422)
        self.assertEqual(self.contacts(), before)

    def test_first_contact_update_initializes_missing_values(self):
        roster.update_school_student_contact_fields(
            "two", "ABC", roster.SchoolStudentContacts(student_phone="2125550103"), "principal")
        row = self.db.execute("SELECT * FROM verifyd_safety_managed_student_contacts WHERE school_id='two'").fetchone()
        self.assertEqual((row["student_phone"], row["student_email"]), ("2125550103", ""))
        self.assertEqual(self.contacts()["student_phone"], "2125550100")

    def test_settings_count_pending_students_only(self):
        result = roster.get_managed_roster_settings("one", "principal")
        self.assertEqual(result["staged_count"], 1)
        self.assertEqual(result["roster_count"], 2)

    def test_discard_removes_only_staged_import_and_its_contact_fields(self):
        roster.discard_unapproved_managed_student("one", "ABC", "principal")
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM verifyd_safety_managed_student_contacts").fetchone()[0], 0)
        self.assertEqual(set(map(tuple, self.db.execute(
            "SELECT school_id,local_ref FROM verifyd_safety_managed_students"))), {("one", "DEF"), ("two", "ABC")})

    def test_discard_never_removes_approved_identity(self):
        with self.assertRaises(HTTPException) as error:
            roster.discard_unapproved_managed_student("one", "DEF", "principal")
        self.assertEqual(error.exception.status_code, 409)
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM verifyd_safety_managed_students").fetchone()[0], 3)

    def test_protected_history_prevents_discard_without_losing_contacts(self):
        with self.db:
            self.db.execute("INSERT INTO protected_evidence VALUES ('one','ABC')")
        before = self.contacts()
        with self.assertRaises(HTTPException) as error:
            roster.discard_unapproved_managed_student("one", "ABC", "principal")
        self.assertEqual(error.exception.status_code, 409)
        self.assertEqual(self.contacts(), before)

    def test_unauthorized_change_does_not_write(self):
        before = self.contacts()
        with patch.object(roster, "_school_admin", side_effect=HTTPException(403)):
            with self.assertRaises(HTTPException):
                self.change(student_email="blocked@example.invalid")
        self.assertEqual(self.contacts(), before)

    def test_stale_preview_cannot_recreate_a_discarded_row(self):
        database = Mock()
        cursor = database.cursor.return_value
        config = dict(school_code="ONE", handle_style="code")
        row = dict(local_ref="ABC", first_name="Alex", last_name="Sample",
                   proposed_handle="ONE_S123456", action="already_staged")
        preview = dict(**config, admin_id="principal", consumed_at=None, valid=True, rows_json=[row])
        cursor.fetchone.side_effect = [preview, config, None, None]
        payload = roster.ManagedRosterCommit(preview_id="preview-one", confirm_pending_only=True)
        with patch.object(roster, "get_db", lambda: nullcontext(database)):
            with self.assertRaises(HTTPException) as error:
                roster.commit_managed_roster("one", payload, "principal")
        self.assertEqual(error.exception.status_code, 409)
        self.assertFalse(any("INSERT INTO" in call.args[0] for call in cursor.execute.call_args_list))


class GuardianMail(unittest.TestCase):
    def test_action_needed_links_to_safety_and_explains_confirmation(self):
        database = Mock()
        cursor = database.cursor.return_value
        cursor.fetchall.return_value = [dict(
            request_id="request", guardian_id="guardian", suggested_handle="SampleChild", school_name="A & B",
            email_lower="guardian@example.invalid", email_verified=True, approval_email_status="pending")]
        with patch.object(activation, "get_db", lambda: nullcontext(database)), \
             patch.object(activation, "_send", return_value=True) as send:
            result = activation._notify_parent_after_approval("one", ["request"])
        self.assertTrue(result["sent"])
        body = send.call_args.args[0]["html"]
        self.assertIn('href="https://vfvid.com/Safety"', body)
        self.assertNotIn("/voice", body)
        self.assertIn("activation code", body)
        self.assertIn("A &amp; B", body)
        for step in ("Parent / Guardian setup", "Open family tools", "My children",
                     "Additional enrollment tools", "check earlier requests"):
            self.assertIn(step, body)


if __name__ == "__main__":
    unittest.main()
