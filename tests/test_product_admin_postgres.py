"""Run real reporting SQL only against the explicitly supplied disposable DB."""
import os
import unittest
from test_product_admin import admin

@unittest.skipUnless(os.getenv("PRODUCT_TEST_DB"), "requires disposable reporting test database")
class PostgreSQLProductTest(unittest.TestCase):
    def test_all_four_products(self):
        import psycopg2
        from psycopg2.extras import RealDictCursor
        conn = psycopg2.connect(os.environ["PRODUCT_TEST_DB"], cursor_factory=RealDictCursor)
        try:
            with conn.cursor() as cur:
                cur.execute("""CREATE TABLE verifyd_identities (
                    id text primary key, email_lower text, handle text, display_name text, status text, created_at text);
                    INSERT INTO verifyd_identities VALUES
                    ('teacher','t@example.test','teacher','Teacher','active','2026-01-01'),
                    ('student','s@example.test','student','Student','active','2026-01-01'),
                    ('handle','h@example.test','handle','Handle','handle_only','2026-01-01'),
                    ('other','o@example.test','other','Other','active','2026-01-01');
                    CREATE TABLE verifyd_docs_sessions (owner_email text, expires_at timestamptz);
                    INSERT INTO verifyd_docs_sessions VALUES ('D@EXAMPLE.TEST',NOW()+interval '1 hour'),('old@example.test',NOW()-interval '1 hour');
                    CREATE TABLE verifyd_docs_bulk_access (owner_email text, submitted_at timestamptz);
                    INSERT INTO verifyd_docs_bulk_access VALUES ('d@example.test',NOW());
                    CREATE TABLE verifyd_circle_teacher_profiles (identity_id text, updated_at timestamptz);
                    INSERT INTO verifyd_circle_teacher_profiles VALUES ('teacher',NOW());
                    CREATE TABLE verifyd_circle_classes (teacher_id text, created_at timestamptz);
                    INSERT INTO verifyd_circle_classes VALUES ('teacher',NOW());
                    CREATE TABLE verifyd_circle_class_members (student_id text, requested_at timestamptz, status text);
                    INSERT INTO verifyd_circle_class_members VALUES ('student',NOW(),'approved'),('other',NOW(),'pending');
                    CREATE TABLE verifyd_circle_class_assignments (author_id text, created_at timestamptz, status text);
                    INSERT INTO verifyd_circle_class_assignments VALUES ('teacher',NOW(),'published'),('teacher',NOW(),'draft');
                    CREATE TABLE verifyd_circle_class_submissions (student_id text, submitted_at timestamptz);
                    INSERT INTO verifyd_circle_class_submissions VALUES ('student',NOW()),('other',NULL);
                    CREATE TABLE verifyd_circle_personal_coursework (identity_id text, updated_at timestamptz);
                    INSERT INTO verifyd_circle_personal_coursework VALUES ('student',NOW());
                    CREATE TABLE verifyd_therapy_professional_applications (identity_id text, submitted_at timestamptz);
                    INSERT INTO verifyd_therapy_professional_applications VALUES ('teacher',NOW());
                    CREATE TABLE verifyd_therapy_rank_sessions (identity_id text, created_at timestamptz, completed_at timestamptz);
                    INSERT INTO verifyd_therapy_rank_sessions VALUES ('student',NOW(),NOW());
                    CREATE TABLE verifyd_universal_handle_registry (identity_id text, created_at timestamptz);
                    INSERT INTO verifyd_universal_handle_registry VALUES ('handle',NOW());
                    CREATE TABLE verifyd_handle_certificates (identity_id text, issued_at timestamptz);
                    INSERT INTO verifyd_handle_certificates VALUES ('handle',NOW());""")
                docs = admin._product_report(cur,"docs")
                self.assertEqual(docs["summary"],{"accounts":1,"active_accounts":1,"sessions":1,"bulk_jobs":1})
                classroom = admin._product_report(cur,"classroom")
                self.assertEqual(classroom["summary"]["accounts"],2)
                self.assertEqual(classroom["summary"]["assignments"],1)
                self.assertEqual(classroom["summary"]["submissions"],1)
                therapy = admin._product_report(cur,"therapy")
                self.assertEqual(therapy["summary"]["completed_sessions"],1)
                handle = admin._product_report(cur,"handle")
                self.assertEqual(handle["summary"]["accounts"],1)
                self.assertEqual(handle["summary"]["handle_only_registrations"],1)
                self.assertEqual(handle["users"][0]["id"],"handle")
        finally:
            conn.rollback()
            conn.close()
