"""Isolated real-Postgres outbox + native provider boundary; synthetic fixtures only."""
import os
import unittest
from contextlib import contextmanager
from unittest.mock import Mock, patch
from uuid import uuid4
from fastapi import HTTPException
import psycopg2
from psycopg2.extras import RealDictCursor
import trust_voice_school_incident_chat as chat
import trust_voice_safety_native_push as native
import trust_voice_push as push

@unittest.skipUnless(os.getenv("SAFETY_ISOLATED_DB"),"requires disposable local postgres")
class IsolatedSafetyRouting(unittest.TestCase):
    def setUp(self):
        dsn=os.environ["SAFETY_ISOLATED_DB"]
        assert dsn.startswith("postgresql://postgres:disposable@127.0.0.1:5432/safety_isolated")
        schema="fixture_"+uuid4().hex
        @contextmanager
        def db():
            conn=psycopg2.connect(dsn,cursor_factory=RealDictCursor)
            try:
                with conn:
                    conn.cursor().execute("SET LOCAL search_path TO "+schema)
                    yield conn
            finally:
                conn.close()
        self.db=db
        with db() as con:
            cur=con.cursor()
            cur.execute("CREATE SCHEMA "+schema)
            cur.execute("""CREATE TABLE verifyd_voice_sessions(session_id TEXT,identity_id TEXT,revoked_at TIMESTAMPTZ);
            CREATE TABLE verifyd_safety_training_reports(report_id TEXT PRIMARY KEY,school_id TEXT,report_mode TEXT,closed_at TIMESTAMPTZ);
            CREATE TABLE verifyd_safety_incident_outbox(report_id TEXT,recipient_id TEXT,event_key TEXT,state TEXT DEFAULT 'pending',
                attempts INT DEFAULT 0,accepted INT DEFAULT 0,attempted_at TIMESTAMPTZ,created_at TIMESTAMPTZ DEFAULT now());""")
            native.schema(cur)
            cur.execute("INSERT INTO verifyd_voice_sessions VALUES ('s1','guardian',NULL),('s2','guardian',NULL),('s3','revoked',now()),('s4','unrelated',NULL)")
            for identity,session,transport in [('guardian','s1','fcm'),('guardian','s2','apns-production'),('revoked','s3','fcm'),('unrelated','s4','fcm')]:
                cur.execute("INSERT INTO verifyd_safety_native_devices VALUES(%s,%s,%s,%s,%s,%s)",(str(uuid4()),transport,identity,session,uuid4().hex,"synthetic-ciphertext"))
            cur.execute("INSERT INTO verifyd_safety_training_reports VALUES('report','synthetic-school','test',NULL)")
            for identity in ['guardian','revoked','unauthorized','unrelated']:
                cur.execute("INSERT INTO verifyd_safety_incident_outbox(report_id,recipient_id,event_key) VALUES('report',%s,'reply:synthetic')",(identity,))
        self.enterContext(patch.object(chat,"get_db",db))
        self.enterContext(patch.object(native,"get_db",db))
        self.enterContext(patch.object(chat,"_active_subscriptions",return_value=[]))
        self.enterContext(patch.object(push,"_enabled",return_value=False))
        self.enterContext(patch.object(chat,"_record_event"))
        self.enterContext(patch.dict(os.environ,{"VERIFYD_SAFETY_NATIVE_PUSH_ENABLED":"true","VERIFYD_SAFETY_TEST_NOTIFICATIONS_ENABLED":"1","VERIFYD_SAFETY_TEST_NOTIFICATION_SCHOOL_IDS":"synthetic-school","VERIFYD_SAFETY_LIVE_ALERTS_ENABLED":"0","VERIFYD_SAFETY_FCM_PROJECT_ID":"synthetic-project"}))
        def authorize(cur,report,recipient):
            if recipient not in {"guardian","revoked"}:
                raise HTTPException(403)
            return {"closed_at":None}
        self.enterContext(patch.object(chat,"_family_chat_authorize",side_effect=authorize))
        cipher=Mock();cipher.decrypt.return_value=b"synthetic-token"
        self.enterContext(patch.dict("sys.modules",{"trust_voice_native_calls":Mock(_token_cipher=Mock(return_value=cipher),_provider_token=Mock(return_value="synthetic")),
            "trust_voice_android_calls":Mock(_access_token=Mock(return_value="synthetic"))}))
        self.provider=self.enterContext(patch("httpx.Client")).return_value.__enter__.return_value
        self.provider.post.return_value=Mock(is_success=True,status_code=200)
    def test_native_only_reply_and_retry_dedup(self):
        result=chat._dispatch("report","reply:synthetic")
        self.assertEqual(result["push_provider_accepted"],2)
        self.assertFalse(result["device_delivery_confirmed"])
        self.assertEqual(self.provider.post.call_count,2)
        for call in self.provider.post.call_args_list:
            body=call.kwargs["json"]
            self.assertNotIn("synthetic-school",repr(body))
            self.assertNotIn("reply:synthetic",repr(body))
            if "fcm.googleapis.com" in call.args[0]:
                android=body["message"]["android"]
                self.assertEqual(android["data"]["notice"],"message")
                self.assertEqual(android["priority"],"NORMAL")
            else:
                self.assertEqual(call.kwargs["headers"]["apns-topic"],"com.verifyd.safety")
                self.assertEqual(call.kwargs["headers"]["apns-push-type"],"alert")
        with self.db() as con:
            cur=con.cursor();cur.execute("SELECT recipient_id,state,attempts FROM verifyd_safety_incident_outbox")
            rows={r["recipient_id"]:r for r in cur.fetchall()}
        self.assertEqual(rows["guardian"]["state"],"attempted")
        for who in ["revoked","unauthorized","unrelated"]:
            self.assertEqual(rows[who]["attempts"],0)
        self.assertEqual(chat._dispatch("report","reply:synthetic")["push_provider_accepted"],0)
        self.assertEqual(self.provider.post.call_count,2)
    def test_closed_report_and_disabled_school_no_delivery(self):
        with patch.dict(os.environ,{"VERIFYD_SAFETY_TEST_NOTIFICATION_SCHOOL_IDS":"another-school"}):
            self.assertEqual(chat._dispatch("report","reply:synthetic")["push_provider_accepted"],0)
        with self.db() as con:
            con.cursor().execute("UPDATE verifyd_safety_training_reports SET closed_at=now()")
        self.assertEqual(chat._dispatch("report","reply:synthetic")["push_provider_accepted"],0)
        self.provider.post.assert_not_called()

    def test_supervised_native_scope_and_revocation(self):
        import datetime
        school="synthetic-school"
        with self.db() as con:
            cur=con.cursor()
            cur.execute("""CREATE TABLE verifyd_safety_student_device_sessions(
                session_hash TEXT PRIMARY KEY,school_id TEXT,student_id TEXT,revoked_at TIMESTAMPTZ,expires_at TIMESTAMPTZ);
                INSERT INTO verifyd_safety_student_device_sessions VALUES('hash', 'synthetic-school','student',NULL,NOW()+INTERVAL '1 hour');""")
            cur.execute("""INSERT INTO verifyd_safety_student_native_devices VALUES(%s,'fcm','student','synthetic-school','hash','digest','cipher')""",(str(uuid4()),))
        with patch.dict(os.environ,{"VERIFYD_SAFETY_STUDENT_NATIVE_PUSH_ENABLED":"true",
                                    "VERIFYD_SAFETY_STUDENT_NATIVE_PUSH_SCHOOL_IDS":school}):
            with patch("trust_voice_school_student_device._session_by_digest",return_value={"school_id":school,"student_id":"student"}):
                self.assertEqual(native.deliver("student","urgent","synthetic",30),(0,0))
                self.assertEqual(native.deliver("student","urgent","synthetic",30,student_school_id="wrong-school"),(0,0))
                self.assertEqual(native.deliver("student","message","synthetic",30,student_school_id=school),(0,0))
                self.assertEqual(native.deliver("student","urgent","synthetic",30,student_school_id=school),(1,1))
                self.assertEqual(self.provider.post.call_count,1)
                with self.db() as con:
                    con.cursor().execute("UPDATE verifyd_safety_student_device_sessions SET revoked_at=NOW()")
                self.assertEqual(native.deliver("student","urgent","synthetic",30,student_school_id=school),(0,0))
                self.assertEqual(self.provider.post.call_count,1)

    def test_supervised_native_revoked_at_preflight(self):
        with patch.dict(os.environ,{"VERIFYD_SAFETY_STUDENT_NATIVE_PUSH_ENABLED":"true",
                                   "VERIFYD_SAFETY_STUDENT_NATIVE_PUSH_SCHOOL_IDS":"synthetic-school"}):
            with patch("trust_voice_school_student_device._session_by_digest",side_effect=HTTPException(401)):
                self.assertFalse(native._current_device({"session_hash":"synthetic"},"student","synthetic-school"))

    def test_supervised_native_feature_off(self):
        with patch.dict(os.environ,{"VERIFYD_SAFETY_STUDENT_NATIVE_PUSH_ENABLED":"false"}):
            self.assertEqual(native._student_devices("student","synthetic-school"),[])

    def test_supervised_native_optout_allowed_after_feature_disabled(self):
        installation=uuid4()
        school="synthetic-school"
        with self.db() as con:
            cur=con.cursor()
            cur.execute("""INSERT INTO verifyd_safety_student_native_devices VALUES
                (%s,'fcm','student','synthetic-school','hash','digest','cipher'),
                (%s,'apns-production','other-student','other-school','other-hash','other-digest','other-cipher')""",
                (str(installation),str(installation)))
        with patch.dict(os.environ,{"VERIFYD_SAFETY_STUDENT_NATIVE_PUSH_ENABLED":"false",
                                    "VERIFYD_SAFETY_STUDENT_NATIVE_PUSH_SCHOOL_IDS":""}):
            with patch("trust_voice_school_student_device._session",return_value={"school_id":school,"student_id":"student"}), \
                 patch("trust_voice_school_student_device._digest",return_value="hash"):
                with self.assertRaises(HTTPException) as error:
                    native._student_context("synthetic-session")
                self.assertEqual(error.exception.status_code,503)
                self.assertEqual(native.unregister_student(installation,"synthetic-session"),{"registered":False})
            with patch("trust_voice_school_student_device._session",side_effect=HTTPException(401)):
                with self.assertRaises(HTTPException) as error:
                    native.unregister_student(installation,"invalid-session")
                self.assertEqual(error.exception.status_code,401)
        with self.db() as con:
            cur=con.cursor()
            cur.execute("SELECT identity_id FROM verifyd_safety_student_native_devices WHERE installation=%s",(str(installation),))
            self.assertEqual([r["identity_id"] for r in cur.fetchall()],["other-student"])
        self.provider.post.assert_not_called()
