"""Exercise the real roster and school permissions against temporary PostgreSQL tables."""
import os
import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch


DSN = "postgresql://postgres:disposable@127.0.0.1:5432/safety_isolated"


@unittest.skipUnless(os.getenv("SAFETY_ISOLATED_DB") == DSN, "Requires disposable local Safety PostgreSQL")
class DeviceRoster(unittest.TestCase):
    def setUp(self):
        import psycopg2
        from psycopg2.extras import RealDictCursor

        db = psycopg2.connect(DSN, cursor_factory=RealDictCursor, connect_timeout=4)
        self.addCleanup(db.close)
        # Keep setup and all reads in this uncommitted transaction, with no application schemas.
        self.cur = db.cursor()
        self.cur.execute("""
            SET LOCAL search_path = pg_temp, pg_catalog;
            SET LOCAL statement_timeout = '3s';
            CREATE TEMP TABLE verifyd_safety_training_members (school_id text, identity_id text, role text);
            CREATE TEMP TABLE verifyd_identities (id text, handle text, display_name text, email_lower text, status text);
            CREATE TEMP TABLE verifyd_safety_student_device_sessions
                (school_id text, student_id text, revoked_at timestamptz, expires_at timestamptz);
            CREATE TEMP TABLE verifyd_safety_school_admin_delegations
                (school_id text, identity_id text, accepted_at timestamptz, revoked_at timestamptz);
            CREATE TEMP TABLE verifyd_safety_training_signoffs
                (school_id text, actor_id text, subject_id text, kind text, policy_version text, revoked_at timestamptz);
            CREATE TEMP TABLE verifyd_safety_training_guardians (school_id text, guardian_id text, child_id text);
            INSERT INTO verifyd_safety_training_members VALUES
                ('here','p','principal'), ('here','admin','responder'), ('here','staff','responder'),
                ('here','g','guardian'), ('here','a','student'), ('here','b','student'),
                ('here','independent','student'), ('away','other','student');
            INSERT INTO verifyd_identities SELECT identity_id,identity_id,identity_id,
                CASE WHEN identity_id='b' THEN 'b@example.invalid' ELSE identity_id||'@child.verifyd.invalid' END,
                CASE WHEN identity_id='independent' THEN 'active' ELSE 'supervised_child' END
                FROM verifyd_safety_training_members;
            INSERT INTO verifyd_safety_student_device_sessions VALUES
                ('here','a',NULL,now()+interval '1 minute'), ('here','b',now(),now()+interval '1 minute'),
                ('here','b',NULL,now()-interval '1 minute'), ('away','b',NULL,now()+interval '1 minute');
            INSERT INTO verifyd_safety_school_admin_delegations VALUES
                ('here','admin',now(),NULL), ('here','staff',now(),now());
            INSERT INTO verifyd_safety_training_guardians VALUES ('here','g','a');
        """)
        # Isolate unrelated authentication, calling and notification dependencies.
        with patch.dict(sys.modules, {
            "database": SimpleNamespace(get_db=None, is_valid_email=None),
            "trust_voice_messages": SimpleNamespace(_identity_from_bearer=None),
            "trust_voice_signaling": SimpleNamespace(_identity_by_handle=None, _normalize_handle=None),
            "trust_voice_permissions": SimpleNamespace(trust_circle_contains=None),
            "trust_voice_blocking": SimpleNamespace(identities_blocked=None),
            "trust_voice_push": SimpleNamespace(notify_identity_push=None, _enabled=None,
                                                _configured=None, _active_subscriptions=None),
        }):
            import trust_voice_school_student_device as roster

        self.cur.executemany("""
            INSERT INTO verifyd_safety_training_signoffs VALUES ('here',%s,%s,%s,%s,NULL)
        """, [('p', '', 'school', roster.POLICY_VERSION), ('g', 'a', 'guardian', roster.POLICY_VERSION),
              ('a', 'a', 'student', roster.POLICY_VERSION)])
        self.roster = roster
        for scope in (
            patch.dict(os.environ, VERIFYD_SAFETY_TRAINING_ENABLED="1", VERIFYD_SAFETY_STUDENT_DEVICE_ENABLED="1",
                       VERIFYD_SAFETY_STUDENT_DEVICE_SCHOOL_IDS="here", VERIFYD_SAFETY_STUDENT_CONDUCT_ENABLED="0"),
            patch.object(roster, "_schema", lambda: None),
            patch.object(roster, "_actor", lambda identity: {"id": identity}),
            patch.object(roster, "get_db", lambda: nullcontext(db)),
        ):
            scope.start()
            self.addCleanup(scope.stop)

    def test_principal_and_accepted_admin_see_only_current_school_supervised_students(self):
        for actor in ("p", "admin"):
            with self.subTest(actor=actor):
                rows = self.roster.device_student_roster("here", actor)["students"]
                self.assertEqual([r["student_id"] for r in rows], ["a", "b"])
                self.assertEqual([r["managed_account_address"] for r in rows], ["a@child.verifyd.invalid", None])
                self.assertNotIn("b@example.invalid", str(rows))
                self.assertFalse(any(r["managed_account_mailbox"] for r in rows))
                for field in ("has_current_device_session", "guardian_acknowledged", "student_acknowledged"):
                    self.assertEqual([r[field] for r in rows], [True, False])

    def test_membership_delegation_and_school_authorization_are_required(self):
        for school, actor in (("here", "a"), ("here", "g"), ("here", "staff"), ("here", "other"), ("away", "p")):
            with self.subTest(school=school, actor=actor), self.assertRaises(self.roster.HTTPException) as error:
                self.roster.device_student_roster(school, actor)
            self.assertEqual(error.exception.status_code, 403)
        self.cur.execute("UPDATE verifyd_safety_training_signoffs SET revoked_at=now() WHERE kind='school'")
        for actor in ("p", "admin"):
            with self.assertRaises(self.roster.HTTPException) as error:
                self.roster.device_student_roster("here", actor)
            self.assertEqual(error.exception.status_code, 403)
