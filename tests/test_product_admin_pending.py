"""Owner dashboard badges. SQL fixtures run only in the disposable reporting DB."""
import json
import os
import unittest
from contextlib import contextmanager
from unittest.mock import patch

from fastapi import FastAPI, HTTPException, Response
from test_product_admin import admin


class PendingReviewAccess(unittest.TestCase):
    def test_header_only_and_no_db_access_before_authentication(self):
        app = FastAPI()
        app.include_router(admin.router, prefix="/trust-voice")
        route = app.openapi()["paths"]["/trust-voice/admin/pending-reviews"]["get"]
        self.assertIn(("header", "x-verifyd-admin-key"),
                      {(p["in"], p["name"].lower()) for p in route["parameters"]})
        self.assertFalse(any(p["in"] == "query" for p in route["parameters"]))
        with patch.object(admin, "get_db") as db:
            for configured, supplied in [("test-key", ""), ("test-key", "wrong"),
                                         ("", "test-key"), ("  ", "  ")]:
                with self.subTest(configured=configured, supplied=supplied):
                    with patch.dict(os.environ, ADMIN_KEY=configured):
                        with self.assertRaises(HTTPException) as caught:
                            admin.pending_reviews(Response(), supplied)
                        self.assertEqual(caught.exception.status_code, 401)
            db.assert_not_called()


FLAGS = {
    "ADMIN_KEY": "test-key",
    "VERIFYD_TRUST_VOICE_ENABLED": "1",
    "VERIFYD_CIRCLE_CLASSROOM_ENABLED": "1",
    "VERIFYD_CIRCLE_THERAPY_REGISTRATION_ENABLED": "1",
    "VERIFYD_SAFETY_LIVE_COMMS_ENABLED": "1",
    "VERIFYD_SAFETY_DISTRICT_CONNECT_ENABLED": "1",
    "VERIFYD_SAFETY_DISTRICT_INVITATIONS_ENABLED": "0",
    "VERIFYD_WALLET_DISABLED": "0",
    "VERIFYD_WALLET_REQUESTS": "1",
    "VERIFYD_CIRCLE_RANKING_ENABLED": "1",
}


@unittest.skipUnless(os.getenv("PRODUCT_TEST_DB"), "requires disposable reporting test database")
class PendingReviewCounts(unittest.TestCase):
    def setUp(self):
        import psycopg2
        from psycopg2.extras import RealDictCursor

        conn = psycopg2.connect(os.environ["PRODUCT_TEST_DB"], cursor_factory=RealDictCursor)
        self.addCleanup(conn.close)
        self.addCleanup(conn.rollback)
        self.cur = conn.cursor()
        self.addCleanup(self.cur.close)

        @contextmanager
        def reporting_db():
            # Keep DDL and data in the same uncommitted transaction for each test.
            yield conn

        env = patch.dict(os.environ, FLAGS)
        env.start()
        self.addCleanup(env.stop)
        db = patch.object(admin, "get_db", reporting_db)
        db.start()
        self.addCleanup(db.stop)

    def report(self):
        response = Response()
        data = admin.pending_reviews(response, "test-key")
        self.assertIn("no-store", response.headers["Cache-Control"])
        self.assertNotIn("private-fixture", json.dumps(data, default=str))
        self.assertEqual(data["total"], sum(n for n in data["counts"].values() if n is not None))
        return data

    def test_handle_counts_only_undecided_cases_and_keeps_missing_sources_unknown(self):
        self.cur.execute("""
            CREATE TABLE vf_org_requests (id text, state text, notified boolean, email text, evidence jsonb);
            INSERT INTO vf_org_requests
                SELECT 'private-fixture-' || n, state, n <> 1, 'private-fixture@example.test',
                       '{"name":"private-fixture"}'::jsonb
                FROM unnest(ARRAY['pending','pending','approved','active','rejected','information','revoked'])
                     WITH ORDINALITY AS v(state,n);
        """)
        result = self.report()
        self.assertEqual(result["counts"]["handle"], 2)
        self.assertEqual(result["queues"]["handle"]["organizations"], 2)
        self.assertNotIn("handle", result["incomplete"])
        self.assertIsNone(result["counts"]["therapy"])
        self.assertIn("therapy", result["incomplete"])
        self.assertEqual(result["total"], 2)
        self.cur.execute("UPDATE vf_org_requests SET state='approved' WHERE state='pending' AND notified")
        self.assertEqual(self.report()["counts"]["handle"], 1)
        self.cur.execute("UPDATE vf_org_requests SET state='information' WHERE state='pending'")
        self.assertEqual(self.report()["counts"]["handle"], 0)

    def test_schema_drift_does_not_hide_healthy_queues_or_abort_the_transaction(self):
        self.cur.execute("""
            CREATE TABLE vf_org_requests (legacy_state text);
            INSERT INTO vf_org_requests VALUES ('pending');
            CREATE TABLE verifyd_circle_rank_card_requests (status text);
            INSERT INTO verifyd_circle_rank_card_requests VALUES ('requested');
        """)
        partial = self.report()
        self.assertIn("handle", partial["incomplete"])
        self.assertIsNone(partial["counts"]["handle"])
        self.assertEqual(partial["counts"]["circle"], 1)
        self.assertEqual(partial["total"], 1)
        self.cur.execute("ALTER TABLE vf_org_requests RENAME COLUMN legacy_state TO state")
        self.assertEqual(self.report()["total"], 2)

    def test_owner_queues_exclude_ineligible_requests_and_student_enrollments(self):
        self.cur.execute("""
            CREATE TABLE verifyd_identities (id text PRIMARY KEY, status text, email_verified boolean);
            INSERT INTO verifyd_identities VALUES
                ('a','active',true),('b','active',true),('expired','active',true),
                ('former','active',true),('disabled','inactive',true),('unverified','active',false);
            CREATE TABLE verifyd_safety_school_applications (applicant_id text, status text);
            INSERT INTO verifyd_safety_school_applications VALUES ('a','pending'),('b','approved');
            CREATE TABLE verifyd_safety_district_applications (applicant_id text, status text);
            INSERT INTO verifyd_safety_district_applications VALUES ('b','pending'),('a','rejected');
            CREATE TABLE verifyd_safety_training_schools (school_id text PRIMARY KEY);
            INSERT INTO verifyd_safety_training_schools VALUES ('school');
            CREATE TABLE verifyd_safety_school_admin_nominations
                (school_id text, candidate_id text, nominated_by text, status text);
            INSERT INTO verifyd_safety_school_admin_nominations VALUES
                ('school','a','b','pending'),('school','b','a','cancelled');
            CREATE TABLE verifyd_therapy_professional_applications
                (identity_id text, status text, license_number text);
            INSERT INTO verifyd_therapy_professional_applications VALUES
                ('a','pending','private-fixture'),('b','approved','private-fixture');
            CREATE TABLE verifyd_circle_teacher_profiles (identity_id text, status text);
            INSERT INTO verifyd_circle_teacher_profiles
                SELECT id, CASE WHEN id='former' THEN 'inactive' ELSE 'active' END FROM verifyd_identities;
            CREATE TABLE verifyd_classroom_checks (identity_id text, state text, expires_at timestamptz);
            INSERT INTO verifyd_classroom_checks
                SELECT id, CASE WHEN id='b' THEN 'confirmed' ELSE 'pending' END,
                       NOW() + CASE WHEN id='expired' THEN INTERVAL '-1 day' ELSE INTERVAL '1 day' END
                FROM verifyd_identities;
            CREATE TABLE verifyd_circle_class_members (student_id text, status text);
            INSERT INTO verifyd_circle_class_members VALUES ('b','pending');
            CREATE TABLE vf_wallet_members (owner_id text, state text);
            INSERT INTO vf_wallet_members VALUES
                ('a','pending'),('b','adult'),('disabled','pending'),('unverified','pending');
            CREATE TABLE vf_wallet_holds (owner_id text, state text);
            INSERT INTO vf_wallet_holds VALUES ('b','requested'),('b','guardian'),('b','reviewed'),
                ('b','cancelled'),('disabled','requested'),('unverified','requested');
        """)
        result = self.report()
        for app, count in {"safety": 3, "therapy": 1, "classroom": 1, "shop": 2}.items():
            with self.subTest(app=app):
                self.assertEqual(result["counts"][app], count)
        self.assertIsNone(result["counts"]["handle"])
        self.assertIn("handle", result["incomplete"])
        with patch.dict(os.environ, VERIFYD_SAFETY_DISTRICT_CONNECT_ENABLED="0",
                        VERIFYD_WALLET_REQUESTS="0"):
            gated = self.report()
            self.assertEqual(gated["counts"]["safety"], 2)
            self.assertNotIn("shop", gated["counts"])
        self.cur.execute("""
            UPDATE verifyd_safety_district_applications SET status='approved' WHERE status='pending';
            UPDATE vf_wallet_holds SET state='reviewed' WHERE state='requested';
            UPDATE verifyd_classroom_checks SET state='confirmed' WHERE identity_id='a';
        """)
        updated = self.report()["counts"]
        self.assertEqual((updated["safety"], updated["shop"], updated["classroom"]), (2, 1, 0))

    def test_circle_counts_distinct_posts_and_reopens_only_for_new_reports(self):
        self.cur.execute("""
            CREATE TABLE verifyd_circle_rank_card_requests (status text);
            INSERT INTO verifyd_circle_rank_card_requests VALUES
                ('requested'),('review'),('approved'),('mailed'),('cancelled');
        """)
        cards = self.report()
        self.assertEqual(cards["counts"]["circle"], 2)
        self.assertIn("circle", cards["incomplete"])
        self.cur.execute("""
            CREATE TABLE verifyd_voice_community_posts (post_id text PRIMARY KEY, deleted_at text);
            INSERT INTO verifyd_voice_community_posts VALUES ('reported',NULL),('reopened',NULL),
                ('closed',NULL),('public',NULL),('both',NULL),('clean',NULL),('deleted','2026-01-06');
            CREATE TABLE verifyd_voice_community_reports (post_id text, created_at text);
            INSERT INTO verifyd_voice_community_reports VALUES
                ('reported','2026-01-02'),('reported','2026-01-03'),
                ('reopened','2026-01-02'),('reopened','2026-01-04'),
                ('closed','2026-01-02'),('closed','2026-01-03'),
                ('both','2026-01-05'),('deleted','2026-01-04');
            CREATE TABLE verifyd_voice_community_moderation_cases
                (post_id text PRIMARY KEY, status text, updated_at text);
            INSERT INTO verifyd_voice_community_moderation_cases VALUES
                ('reopened','reviewed','2026-01-03'),('closed','reviewed','2026-01-03'),
                ('public','pending_public','2026-01-03'),('both','pending_public','2026-01-03');
        """)
        self.assertEqual(self.report()["counts"]["circle"], 6)
        self.cur.execute("""
            UPDATE verifyd_circle_rank_card_requests SET status='approved' WHERE status IN ('requested','review');
            UPDATE verifyd_voice_community_moderation_cases SET status='reviewed', updated_at='2026-01-06';
            UPDATE verifyd_voice_community_posts SET deleted_at='2026-01-06' WHERE post_id='reported';
        """)
        self.assertEqual(self.report()["counts"]["circle"], 0)
        self.cur.execute("INSERT INTO verifyd_voice_community_reports VALUES ('closed','2026-01-07')")
        self.assertEqual(self.report()["counts"]["circle"], 1)

    def test_district_invitation_review_only_after_required_acceptances(self):
        self.cur.execute("""
            CREATE TABLE verifyd_identities (
                id text PRIMARY KEY, status text, email_verified boolean, handle_lower text, email_lower text);
            INSERT INTO verifyd_identities VALUES
                ('p','active',true,'principal','p@example.test'),
                ('d','active',true,'district','d@example.test');
            CREATE TABLE verifyd_safety_training_schools (school_id text);
            INSERT INTO verifyd_safety_training_schools VALUES ('s1');
            CREATE TABLE verifyd_safety_training_members (school_id text,identity_id text,role text);
            INSERT INTO verifyd_safety_training_members VALUES ('s1','p','principal');
            CREATE TABLE verifyd_safety_districts (
                district_id text,verified_at timestamptz,verified_by text,revoked_at timestamptz);
            INSERT INTO verifyd_safety_districts VALUES ('district',NOW(),'reviewer',NULL);
            CREATE TABLE verifyd_safety_district_school_links (
                school_id text,district_id text,verified_at timestamptz,revoked_at timestamptz,
                school_accepted_at timestamptz,district_accepted_at timestamptz);
            INSERT INTO verifyd_safety_district_school_links VALUES ('s1','district',NULL,NULL,NOW(),NULL);
            CREATE TABLE verifyd_safety_district_member_requests (
                invitation_id text,identity_id text,district_id text,status text);
            INSERT INTO verifyd_safety_district_member_requests VALUES ('v','d','district','pending');
            CREATE TABLE verifyd_safety_district_members (
                district_id text,identity_id text,role text,verified_at timestamptz,verified_by text,
                accepted_at timestamptz,revoked_at timestamptz);
            INSERT INTO verifyd_safety_district_members VALUES ('district','d','deputy',NOW(),'owner',NOW(),NULL);
            CREATE TABLE verifyd_safety_district_invitations (
                invitation_id text,district_id text,school_id text,role text,email text,handle_lower text,
                recipient_id text,approved_by text,expires_at timestamptz,accepted_at timestamptz,
                approved_at timestamptz,revoked_at timestamptz);
            INSERT INTO verifyd_safety_district_invitations VALUES
                ('v','district','s1','deputy','d@example.test','district','d','p',NOW()+interval '1 day',NOW(),NOW(),NULL);
        """)
        self.assertNotIn("district_members", self.report()["queues"]["safety"])
        with patch.dict(os.environ, VERIFYD_SAFETY_DISTRICT_INVITATIONS_ENABLED="1",
                        VERIFYD_SAFETY_LIVE_COMMS_SCHOOL_IDS="other, s1"):
            def counts():
                queues = self.report()["queues"]["safety"]
                return queues["school_links"], queues["district_members"]
            self.assertEqual(counts(), (0, 0))
            self.cur.execute("UPDATE verifyd_safety_district_school_links SET district_accepted_at=NOW()")
            self.assertEqual(counts(), (1, 0))
            with patch.dict(os.environ, VERIFYD_SAFETY_LIVE_COMMS_SCHOOL_IDS="other"):
                self.assertEqual(counts(), (0, 0))
            self.cur.execute("UPDATE verifyd_safety_district_school_links SET verified_at=NOW()")
            self.assertEqual(counts(), (0, 1))
            self.cur.execute("UPDATE verifyd_safety_district_invitations SET expires_at=NOW()-interval '1 day'")
            self.assertEqual(counts(), (0, 0))
