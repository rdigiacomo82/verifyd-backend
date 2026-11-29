"""Real PostgreSQL destructive tests; isolated CI database only, never production."""
import os
import unittest
from contextlib import contextmanager
from unittest.mock import patch
import psycopg2
from psycopg2.extras import RealDictCursor
import trust_voice_account_deletion as route
import trust_voice_account_erasure as erasure

URL = os.getenv('VERIFYD_ACCOUNT_ERASURE_TEST_PG_URL', '')

@contextmanager
def db():
    conn = psycopg2.connect(URL, cursor_factory=RealDictCursor)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

@unittest.skipUnless(URL, 'Disposable PostgreSQL URL required')
class ErasureTests(unittest.TestCase):
    def setUp(self):
        # Dedicated CI database has no real users. Never import a production URL.
        with db() as c:
            c.cursor().execute('DROP SCHEMA public CASCADE; CREATE SCHEMA public')
        with patch('trust_voice_identity.get_db', db):
            from trust_voice_identity import _ensure_identity_schema
            _ensure_identity_schema()
        with db() as c:
            q=c.cursor()
            for identity in ('alice','bob'):
                q.execute("""INSERT INTO verifyd_identities
                    (id,email_lower,handle,handle_lower,display_name,created_at,updated_at)
                    VALUES(%s,%s,%s,%s,%s,'now','now')""",(identity,identity+'@example.invalid',identity,identity,identity))
            q.execute("""CREATE TABLE verifyd_voice_sessions(session_id text PRIMARY KEY,identity_id text,revoked_at text);
                CREATE TABLE verifyd_native_call_devices(identity_id text,token_ciphertext text);
                CREATE TABLE verifyd_voice_messages(message_id text PRIMARY KEY,sender_identity_id text,body text);
                CREATE TABLE verifyd_voice_attachments(attachment_id text PRIMARY KEY,uploader_identity_id text,storage_key text);
                CREATE TABLE verifyd_voice_voicemail_reviews(attachment_id text REFERENCES verifyd_voice_attachments ON DELETE CASCADE,recipient_identity_id text,result_json jsonb);
                CREATE TABLE verifyd_identity_media(identity_id text,image_bytes bytea);
                CREATE TABLE verifyd_circle_class_submissions(student_id text,response text);
                CREATE TABLE verifyd_safety_school_admin_delegations(identity_id text,approved_by text);
                CREATE TABLE verifyd_safety_training_schools(school_id text PRIMARY KEY,created_by text NOT NULL REFERENCES verifyd_identities(id));
                CREATE TABLE verifyd_circle_classes(class_id text PRIMARY KEY,teacher_id text REFERENCES verifyd_identities(id) ON DELETE CASCADE,title text,join_hash text);
                CREATE TABLE verifyd_safety_staff_invites(accepted_identity_id text REFERENCES verifyd_identities(id),staff_name text,staff_email text,proposed_handle text);
                INSERT INTO verifyd_voice_sessions VALUES('s1','alice',NULL),('s2','alice',NULL),('s3','bob',NULL);
                INSERT INTO verifyd_native_call_devices VALUES('alice','private-token'),('bob','bob-token');
                INSERT INTO verifyd_voice_messages VALUES('m1','alice','private'),('m2','bob','bob message');
                INSERT INTO verifyd_voice_attachments VALUES('a1','alice','alice/blob'),('a2','bob','bob/blob');
                INSERT INTO verifyd_voice_voicemail_reviews VALUES('a1','bob','{}');
                INSERT INTO verifyd_identity_media VALUES('alice','private'),('bob','private');
                INSERT INTO verifyd_safety_school_admin_delegations VALUES('alice','bob');
                INSERT INTO verifyd_safety_training_schools VALUES('school','alice');
                INSERT INTO verifyd_circle_classes VALUES('class','alice','Alice class','join-secret');
                INSERT INTO verifyd_circle_class_submissions VALUES('bob','Bob homework');
                INSERT INTO verifyd_safety_staff_invites VALUES('alice','Alice Name','alice@example.invalid','alice');""")

    def run_delete(self, fail=False):
        with patch.object(route,'get_db',db),patch.object(route,'_notify_completion'),patch.object(
                erasure,'_erase_objects',side_effect=RuntimeError('storage failed') if fail else None) as objects:
            result=route._erase_now({'id':'alice'})
            return result,objects

    def test_erases_account_all_sessions_content_and_private_storage(self):
        result,objects=self.run_delete()
        self.assertTrue(result['account_deleted'])
        self.assertTrue(result['deletion_complete'])
        objects.assert_called_once_with({('attachments','alice/blob')})
        with db() as c:
            q=c.cursor()
            for table,col in [('verifyd_identities','id'),('verifyd_voice_sessions','identity_id'),
                    ('verifyd_native_call_devices','identity_id'),('verifyd_identity_media','identity_id'),
                    ('verifyd_voice_messages','sender_identity_id'),('verifyd_voice_attachments','uploader_identity_id')]:
                q.execute(f'SELECT count(*) n FROM {table} WHERE {col}=%s',('alice',))
                self.assertEqual(q.fetchone()['n'],0,table)
            q.execute("SELECT status FROM verifyd_identities WHERE id='bob'")
            self.assertEqual(q.fetchone()['status'],'active')
            q.execute("SELECT body FROM verifyd_voice_messages WHERE message_id='m2'")
            self.assertEqual(q.fetchone()['body'],'bob message')
            q.execute("SELECT * FROM verifyd_safety_training_schools")
            school=q.fetchone();self.assertNotEqual(school['created_by'],'alice')
            q.execute("SELECT status,email_lower FROM verifyd_identities WHERE id=%s",(school['created_by'],))
            self.assertEqual(q.fetchone()['status'],'deleted')
            q.execute('SELECT response FROM verifyd_circle_class_submissions')
            self.assertEqual(q.fetchone()['response'],'Bob homework')
            q.execute('SELECT staff_name,staff_email FROM verifyd_safety_staff_invites')
            self.assertEqual(q.fetchone()['staff_email'],'')
            q.execute('SELECT status,identity_id FROM verifyd_voice_account_deletion_requests')
            receipt=q.fetchone();self.assertEqual(receipt['status'],'completed');self.assertNotEqual(receipt['identity_id'],'alice')

    def test_storage_failure_never_marks_completed_and_sql_rolls_back(self):
        with self.assertRaisesRegex(RuntimeError,'storage failed'):
            self.run_delete(fail=True)
        with db() as c:
            q=c.cursor();q.execute("SELECT status FROM verifyd_identities WHERE id='alice'")
            self.assertEqual(q.fetchone()['status'],'active')
            q.execute('SELECT count(*) n FROM verifyd_voice_account_deletion_requests')
            self.assertEqual(q.fetchone()['n'],0)
            q.execute("SELECT count(*) n FROM verifyd_voice_sessions WHERE identity_id='alice'")
            self.assertEqual(q.fetchone()['n'],2)

    def test_authentication_failure_never_erases_another_account(self):
        from fastapi import HTTPException
        with patch.object(route,'_actor',side_effect=HTTPException(401)),patch.object(route,'_erase_now') as erase:
            with self.assertRaises(HTTPException):
                route.create_deletion_request(route.DeleteRequest(confirm='DELETE'),'Bearer invalid')
            erase.assert_not_called()

    def test_second_erasure_with_stale_identity_cannot_delete_bob(self):
        from fastapi import HTTPException
        self.run_delete()
        with self.assertRaises(HTTPException):self.run_delete()


    def test_real_signed_tokens_stop_working_after_erasure(self):
        from fastapi import HTTPException
        import trust_voice_signaling as signaling
        from trust_voice_messages import _identity_from_bearer
        import time
        with patch.object(signaling,'get_db',db),patch.object(signaling,'ensure_persistent_session_schema'),patch.object(signaling,'_secret',return_value=b'disposable-test-secret'):
            persistent=signaling._sign({'purpose':'trust_voice_session','identity_id':'alice','session_id':'s1'})
            legacy=signaling._sign({'purpose':'trust_voice_session','identity_id':'alice','exp':int(time.time())+3600})
            self.assertEqual(_identity_from_bearer('Bearer '+persistent)['id'],'alice')
            self.run_delete()
            for token in (persistent,legacy):
                with self.assertRaises(HTTPException) as exc:
                    _identity_from_bearer('Bearer '+token)
                self.assertEqual(exc.exception.status_code,401)

if __name__=='__main__':unittest.main()
