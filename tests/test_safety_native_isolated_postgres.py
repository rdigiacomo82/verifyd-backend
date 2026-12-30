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

    def test_private_apple_diagnostic_exact_binding_and_shared_cooldown(self):
        from concurrent.futures import ThreadPoolExecutor
        from fastapi import BackgroundTasks
        import hashlib
        import json
        import sys

        token = "ab" * 32
        digest = hashlib.sha256(token.encode()).hexdigest()
        phone = uuid4()
        with self.db() as conn:
            cur = conn.cursor()
            cur.execute("CREATE TABLE verifyd_identities(id TEXT PRIMARY KEY, handle_lower TEXT, status TEXT)")
            cur.execute("INSERT INTO verifyd_identities VALUES ('guardian','@synthetic','active')")
            cur.execute("""INSERT INTO verifyd_safety_native_devices
                VALUES (%s,'apns-production','guardian','s1',%s,'synthetic-iphone')""", (str(phone), digest))
        calls = sys.modules["trust_voice_native_calls"]
        session = {"session_id": "s1", "purpose": "trust_voice_session"}
        calls._auth.return_value = ({"id": "guardian", "handle_lower": "@synthetic"}, session)
        calls._token_cipher.return_value.decrypt.return_value = token.encode()
        self.enterContext(patch.object(native, "_TEST_HANDLE", "synthetic"))
        self.enterContext(patch.object(native, "_TEST_REFERENCE", native._apple_reference(phone, 20817)))
        device = native.AppleTestDevice(installation=phone, token_digest=digest)
        request = native.AppleTest(installation=phone, token_digest=digest, kind="urgent")
        with patch.dict(session, session_id="s2"), self.assertRaises(HTTPException) as mismatch:
            native.apple_test_eligibility(device, "synthetic")
        self.assertEqual(mismatch.exception.status_code, 409)
        result = native.apple_test_eligibility(device, "synthetic")
        self.assertEqual(json.loads(result.body), {"eligible": True})

        def queue(_):
            tasks = BackgroundTasks()
            try:
                response = native.queue_apple_test(request, tasks, "synthetic")
                return response.status_code, tasks.tasks
            except HTTPException as error:
                return error.status_code, tasks.tasks

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(queue, range(2)))
        self.assertEqual(sorted(status for status, _ in results), [202, 429])
        self.assertEqual(sum(len(tasks) for _, tasks in results), 1)
        task = next(tasks[0] for status, tasks in results if status == 202)
        self.provider.post.assert_not_called()
        native._send_apple_test(*task.args)
        self.provider.post.assert_called_once()
        self.assertEqual(self.provider.post.call_args.args[0], "https://api.push.apple.com/3/device/" + token)
        self.assertEqual(self.provider.post.call_args.kwargs["json"]["verifyd_safety"]["type"], "remote_test")
        with self.db() as conn:
            cur = conn.cursor()
            cur.execute("UPDATE verifyd_voice_sessions SET revoked_at=now() WHERE session_id='s1'")
        native._send_apple_test(*task.args)
        self.provider.post.assert_called_once()

    def test_activitykit_scoped_registration_matched_end_and_late_token(self):
        import json
        import sys
        import time
        import safety_live_activity as live

        phone, other = str(uuid4()), str(uuid4())
        alert = "ssbc_" + uuid4().hex
        unrelated = "ssbc_" + uuid4().hex
        digest = live._digest("10"*32)
        with self.db() as conn:
            cur = conn.cursor()
            cur.execute("""CREATE TABLE verifyd_identities(id TEXT PRIMARY KEY, status TEXT);
                INSERT INTO verifyd_identities VALUES ('guardian','active');
                CREATE TABLE verifyd_safety_broadcasts(alert_id TEXT PRIMARY KEY, parent_alert_id TEXT,
                    category TEXT, district_origin_id TEXT, closed_at TIMESTAMPTZ);
                CREATE TABLE verifyd_safety_broadcast_recipients(alert_id TEXT, recipient_id TEXT, revoked_at TIMESTAMPTZ);""")
            for ident in [alert, unrelated]:
                cur.execute("INSERT INTO verifyd_safety_broadcasts VALUES(%s,NULL,'fire',NULL,NULL)", (ident,))
                cur.execute("INSERT INTO verifyd_safety_broadcast_recipients VALUES(%s,'guardian',NULL)", (ident,))
            for install, sid, token in [(phone,"s1",digest),(other,"s2",live._digest("11"*32))]:
                cur.execute("""INSERT INTO verifyd_safety_native_devices
                    VALUES (%s,'apns-production','guardian',%s,%s,'fixture')""", (install,sid,token))
        calls = sys.modules["trust_voice_native_calls"]
        calls._auth.return_value = ({"id":"guardian"}, {"session_id":"s1","purpose":"trust_voice_session"})
        calls._token_cipher.return_value.encrypt.side_effect = lambda arg: b"mock:" + arg[::-1]
        calls._token_cipher.return_value.decrypt.side_effect = lambda arg: arg.removeprefix(b"mock:")[::-1]
        form = live.StartToken(installation=phone, token_digest=digest, start_token="12"*64, ios_major=18)
        proof = json.loads(live.start_token(form, "Bearer mock", None).body)["update_grant"]
        self.assertEqual(json.loads(live.start_token(form, None, proof).body)["update_grant"],proof)

        def send(ident, category):
            live._process(phone,"guardian","s1",digest,category,"verifyd-broadcast-"+ident,False,time.monotonic())

        def clear(ident):
            with self.db() as conn:
                cur = conn.cursor()
                cur.execute("UPDATE verifyd_safety_broadcasts SET closed_at=NOW() WHERE alert_id=%s", (ident,))
                cur.execute("INSERT INTO verifyd_safety_broadcasts VALUES(%s,%s,'all_clear',NULL,NULL)", ("clear"+ident,ident))
                cur.execute("INSERT INTO verifyd_safety_broadcast_recipients VALUES(%s,'guardian',NULL)", ("clear"+ident,))
            send(ident,"all_clear")

        send(alert,"urgent")
        send(alert,"urgent")
        self.provider.post.assert_called_once()
        call = self.provider.post.call_args
        self.assertEqual(call.kwargs["headers"]["apns-push-type"],"liveactivity")
        self.assertEqual(call.args[0],"https://api.push.apple.com/3/device/" + "12"*64)
        key = call.kwargs["json"]["aps"]["attributes"]["key"]
        with self.assertRaises(HTTPException):
            live.update_token(live.UpdateToken(installation=other, activity_key=key, update_token="13"*64), proof)
        clear(unrelated)
        entry = live.UpdateToken(installation=phone, activity_key=key, update_token="13"*64)
        self.assertFalse(json.loads(live.update_token(entry,proof).body)["ended"])
        self.provider.post.assert_called_once()
        with self.db() as conn:
            conn.cursor().execute("UPDATE verifyd_safety_activities SET started=started-1000 WHERE installation=%s", (phone,))
        clear(alert)
        self.assertEqual(self.provider.post.call_count, 2)
        self.assertEqual(self.provider.post.call_args.kwargs["json"]["aps"]["event"],"end")
        self.assertEqual(self.provider.post.call_args.args[0],"https://api.push.apple.com/3/device/" + "13"*64)
        self.assertTrue(json.loads(live.update_token(entry, proof).body)["ended"])
        self.assertEqual(self.provider.post.call_count, 2)
        for phase in ("urgent","all_clear"):
            live.after_alert(phone,"guardian","s1",digest,phase,"safety-test-"+str(uuid4()),private=True)
        self.assertEqual(self.provider.post.call_count,3)
        key = self.provider.post.call_args.kwargs["json"]["aps"]["attributes"]["key"]
        late = live.UpdateToken(installation=phone,activity_key=key,update_token="14"*64)
        self.assertTrue(json.loads(live.update_token(late,proof).body)["ended"])
        self.assertEqual(self.provider.post.call_count,4)
        self.assertEqual(self.provider.post.call_args.args[0],"https://api.push.apple.com/3/device/" + "14"*64)
        with self.db() as conn:
            conn.cursor().execute("UPDATE verifyd_voice_sessions SET revoked_at=now() WHERE session_id='s1'")
        with self.assertRaises(HTTPException):
            live.start_token(form,None,proof)
        with self.assertRaises(HTTPException):
            live.update_token(late,proof)
