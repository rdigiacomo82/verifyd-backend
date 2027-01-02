"""Offline contract and routing checks. No school data, credentials, or network."""
import contextlib
import json
import re
import sqlite3
import sys
import time
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

import httpx
from fastapi import HTTPException
from pydantic import ValidationError
import safety_live_activity as live
import trust_voice_safety_native_push as native

PHONE, OTHER = str(uuid4()), str(uuid4())
APNS, START, UPDATE = "01"*32, "02"*64, "03"*64
TAG = "verifyd-broadcast-ssbc_" + "a"*32
TAG2 = "verifyd-broadcast-ssbc_" + "b"*32


class Cursor:
    """Use SQLite for the SQL tests here. The separate disposable-Postgres suite runs unmodified SQL."""
    def __init__(self, db):
        self.c = db.cursor()

    def execute(self, sql, args=()):
        if sql.startswith("SELECT pg_advisory_xact_lock"):
            return
        if sql.startswith("SELECT to_regclass"):
            sql = "SELECT EXISTS (SELECT 1 FROM sqlite_master WHERE name='verifyd_safety_activities') AS activities"
        sql = re.sub(r" FOR UPDATE(?: OF [ad])?", "", sql).replace("%s", "?")
        self.c.execute(sql, args)

    def fetchone(self):
        return self.c.fetchone()

    def fetchall(self):
        return self.c.fetchall()


class LiveActivityTests(unittest.TestCase):
    def setUp(self):
        db = self.db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.row_factory = sqlite3.Row
        db.executescript("""
            PRAGMA foreign_keys=ON;
            CREATE TABLE verifyd_voice_sessions(identity_id TEXT, session_id TEXT PRIMARY KEY, revoked_at TEXT);
            INSERT INTO verifyd_voice_sessions VALUES('user','session',NULL),('user','other',NULL);
            CREATE TABLE verifyd_identities(id TEXT PRIMARY KEY, status TEXT);
            INSERT INTO verifyd_identities VALUES('user','active');
            CREATE TABLE verifyd_safety_native_devices(installation TEXT, transport TEXT, identity_id TEXT,
                session_id TEXT, digest TEXT, ciphertext TEXT, PRIMARY KEY(installation,transport));
            CREATE TABLE verifyd_safety_student_native_devices(transport TEXT,digest TEXT);
            CREATE TABLE verifyd_safety_broadcasts(alert_id TEXT PRIMARY KEY, category TEXT, parent_alert_id TEXT,
                district_origin_id TEXT, closed_at TEXT);
            CREATE TABLE verifyd_safety_broadcast_recipients(alert_id TEXT,recipient_id TEXT,revoked_at TEXT);
        """)
        for phone, session, token in [(PHONE, 'session', APNS), (OTHER, 'other', 'aa'*32)]:
            db.execute("INSERT INTO verifyd_safety_native_devices VALUES(?,'apns-production','user',?,?,'fixture')",
                       (phone, session, live._digest(token)))
        for tag in (TAG, TAG2):
            value = tag.removeprefix("verifyd-broadcast-")
            db.execute("INSERT INTO verifyd_safety_broadcasts VALUES(?,'fire',NULL,NULL,NULL)", (value,))
            db.execute("INSERT INTO verifyd_safety_broadcast_recipients VALUES(?,'user',NULL)", (value,))
        db.commit()
        self.session = {"purpose":"trust_voice_session", "session_id":"session"}
        self.calls = Mock()
        self.calls._auth.return_value = ({"id":"user"}, self.session)
        self.calls._provider_token.return_value = 'synthetic-provider'
        self.calls._token_cipher.return_value.encrypt.side_effect = lambda b: b'wrapped:' + b[::-1]
        self.calls._token_cipher.return_value.decrypt.side_effect = lambda b: b.removeprefix(b'wrapped:')[::-1]
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        use = stack.enter_context
        use(patch.dict(sys.modules, {"trust_voice_native_calls":self.calls, "trust_voice_android_calls":Mock()}))
        use(patch.object(native, 'get_db', self.connection))
        use(patch.object(native, 'enabled', return_value=True))
        self.web = use(patch('httpx.Client')).return_value.__enter__.return_value
        self.web.post.return_value = httpx.Response(200)
        self.form = dict(installation=PHONE, token_digest=live._digest(APNS), start_token=START, ios_major=18)

    @contextlib.contextmanager
    def connection(self):
        with self.db:
            yield Mock(cursor=lambda:Cursor(self.db))

    def enroll(self, auth="Bearer mock", grant=None, **opts):
        response = live.start_token(live.StartToken(**{**self.form, **opts}), auth, grant)
        self.assertEqual(response.headers["cache-control"], "no-store")
        return json.loads(response.body)

    def send(self, tag=TAG, category='urgent', private=False):
        live._process(PHONE, 'user', 'session', live._digest(APNS), category, tag, private, time.monotonic())

    def clear(self, tag):
        alert = tag.removeprefix("verifyd-broadcast-")
        self.db.execute("UPDATE verifyd_safety_broadcasts SET closed_at='now' WHERE alert_id=?", (alert,))
        self.db.execute("INSERT INTO verifyd_safety_broadcasts VALUES(?,'all_clear',?,NULL,NULL)", ("clear"+alert,alert))
        self.db.execute("INSERT INTO verifyd_safety_broadcast_recipients VALUES(?,'user',NULL)", ("clear"+alert,))
        self.db.commit()
        self.send(tag, "all_clear")

    def update(self, grant, key, token=UPDATE, phone=PHONE):
        response = live.update_token(live.UpdateToken(installation=phone,activity_key=key,update_token=token), grant)
        return json.loads(response.body)

    def status(self, proof, key, phone=PHONE):
        response = live.activity_status(live.ActivityStatus(installation=phone, activity_key=key), proof)
        self.assertEqual(response.headers["cache-control"], "no-store")
        return json.loads(response.body)

    def unavailable(self, code, proof, key, phone=PHONE):
        with self.assertRaises(HTTPException) as error:
            self.status(proof, key, phone)
        self.assertEqual(error.exception.status_code, code)
        self.assertEqual(error.exception.headers["Cache-Control"], "no-store")

    def test_status_recovers_only_the_matching_end_without_token_or_side_effects(self):
        proof = self.enroll()["update_grant"]
        self.send()
        key = self.last("start", START)["attributes"]["key"]
        self.send(TAG2)
        other = self.last("start", START)["attributes"]["key"]
        active = {"registered": True, "ended": False}
        self.assertEqual(self.status(proof, key), active)
        with self.assertLogs(live.log, level="INFO") as logs:
            self.clear(TAG)
            stamp = self.db.execute("SELECT ended FROM verifyd_safety_activities WHERE activity_key=?", (key,)).fetchone()[0]
            changes = self.db.total_changes
            for age in (0, 59, 60, 7200):
                with patch.object(live.time, "time", return_value=stamp+age):
                    self.assertEqual(self.status(proof, key), {"registered": True, "ended": True, "ended_at": stamp})
                    self.assertEqual(self.status(proof, other), active)
            self.assertEqual(self.db.total_changes, changes)
        self.assertEqual(self.web.post.call_count, 2)
        records = " ".join(logs.output)
        self.assertIn("end committed without update token", records)
        self.assertIn("status ended=True", records)
        for value in (key, other, PHONE, START, APNS, proof, TAG, "session", "user"):
            self.assertNotIn(value, records)
        self.assertTrue(self.update(proof, key)["ended"])
        self.last("end", UPDATE)
        self.assertEqual(self.web.post.call_count, 3)
        self.assertEqual(self.status(proof, key)["ended_at"], stamp)
        self.assertEqual(self.web.post.call_count, 3)

    def test_status_rejects_missing_or_invalid_grants_and_wrong_card_or_phone(self):
        self.unavailable(401, "a"*64, str(uuid4()))
        proof = self.enroll()["update_grant"]
        self.send()
        key = self.last("start", START)["attributes"]["key"]
        with patch.dict(self.session, session_id="other"):
            second = self.enroll(installation=OTHER, token_digest=live._digest('aa'*32),
                                 start_token="af"*64)["update_grant"]
        for invalid in (None, "f"*63, "f"*64, second):
            self.unavailable(401, invalid, key)
        self.unavailable(401, proof, key, OTHER)
        self.unavailable(404, second, key, OTHER)
        self.unavailable(404, proof, str(uuid4()))
        with self.assertRaises(ValidationError):
            live.ActivityStatus(installation=PHONE, activity_key=key, update_token=UPDATE)
        with patch.object(native, "enabled", return_value=False):
            self.unavailable(503, proof, key)
        self.web.post.assert_called_once()

    def test_status_revalidates_active_ownership_even_for_an_ended_card(self):
        proof = self.enroll()["update_grant"]
        self.send()
        key = self.last("start", START)["attributes"]["key"]
        self.clear(TAG)
        for change in ("UPDATE verifyd_voice_sessions SET revoked_at='now'",
                       "UPDATE verifyd_identities SET status='disabled'",
                       "UPDATE verifyd_safety_native_devices SET digest='changed'",
                       "UPDATE verifyd_safety_native_devices SET session_id='other'",
                       "DELETE FROM verifyd_safety_native_devices"):
            with self.subTest(change=change):
                self.db.execute(change)
                self.unavailable(401, proof, key)  # The rejected request rolls back the change.
        self.assertTrue(self.status(proof, key)["ended"])
        self.enroll(start_token="")
        self.unavailable(401, proof, key)

    def test_status_private_deadline_and_unapproved_end(self):
        proof = self.enroll()["update_grant"]
        self.send()
        school = self.last("start", START)["attributes"]["key"]
        self.send(TAG, "all_clear")  # No authorized All Clear exists.
        self.send("safety-test-"+str(uuid4()), private=True)
        start = self.last("start", START)
        private = start["attributes"]["key"]
        self.send("safety-test-"+str(uuid4()), "all_clear", private=True)
        with patch.object(live.time, "time", return_value=start["timestamp"] + 119):
            self.assertTrue(self.status(proof, private)["ended"])
            self.assertFalse(self.status(proof, school)["ended"])
        with patch.object(live.time, "time", return_value=start["timestamp"] + 120):
            self.unavailable(404, proof, private)
            self.assertFalse(self.status(proof, school)["ended"])
        self.db.execute("UPDATE verifyd_safety_activities SET ended=started-1")
        self.db.commit()
        self.unavailable(404, proof, school)

    def last(self, event, token):
        call = self.web.post.call_args
        self.assertEqual(call.args, ("https://api.push.apple.com/3/device/"+token,))
        hdr = call.kwargs["headers"]
        self.assertEqual(hdr["apns-topic"],"com.verifyd.safety.push-type.liveactivity")
        self.assertEqual(hdr["apns-push-type"],"liveactivity")
        self.assertEqual(hdr["apns-priority"],"10")
        aps = call.kwargs["json"]["aps"]
        self.assertEqual(aps["event"],event)
        if event == "start":
            self.assertEqual(aps["timestamp"],aps["content-state"]["sentAt"])
            self.assertEqual(hdr["apns-expiration"], "0")
        else:
            self.assertLessEqual(aps["content-state"]["sentAt"], aps["timestamp"])
        self.assertEqual(aps["content-state"]["phase"],"active" if event=="start" else "all_clear")
        for value in ["sound", "session", "user", "fire", TAG, PHONE, token]:
            self.assertNotIn(value,repr(aps))
        return aps

    def test_repeated_urgent_and_isolated_matching_end(self):
        grant = self.enroll()["update_grant"]
        self.send()
        self.send()
        self.web.post.assert_called_once()
        aps = self.last("start", START)
        self.assertEqual(aps["attributes-type"],"SafetyActivityAttributes")
        self.assertIs(aps["attributes"]["isTest"], False)
        self.assertEqual(aps["input-push-token"],1)
        self.assertEqual(aps["stale-date"]-aps["timestamp"],900)
        key = aps["attributes"]["key"]
        self.assertEqual(self.update(grant,key), {"registered":True, "ended":False})
        self.assertEqual(self.update(grant,key,'04'*64)["ended"],False)
        self.clear(TAG2)
        self.web.post.assert_called_once()
        self.db.execute("UPDATE verifyd_safety_activities SET started=started-901")
        self.clear(TAG)
        end = self.last("end", "04"*64)
        self.assertEqual(end["dismissal-date"] - end["content-state"]["sentAt"],60)
        self.assertEqual(end["alert"], {"title": "All Clear",
                                        "body": "For this alert only. Check Safety for other alerts."})
        self.assertNotIn("attributes", end)
        self.assertNotIn("content-available", end)
        self.assertNotIn("stale-date", end)
        self.send()
        self.assertEqual(self.web.post.call_count,2)

    def test_clear_before_update_token_and_no_replay(self):
        grant = self.enroll(ios_major=17)["update_grant"]
        self.send()
        aps = self.last("start",START)
        self.assertNotIn("input-push-token",aps)
        self.clear(TAG)
        self.web.post.assert_called_once()
        for _ in range(2):
            self.assertTrue(self.update(grant, aps["attributes"]["key"])["ended"])
        self.last("end",UPDATE)
        self.assertEqual(self.web.post.call_count,2)

    def test_delayed_or_rotated_token_never_restarts_the_clear_display_window(self):
        grant = self.enroll()["update_grant"]
        self.send()
        key = self.last("start",START)["attributes"]["key"]
        self.clear(TAG)
        ended = self.db.execute("SELECT ended FROM verifyd_safety_activities").fetchone()["ended"]
        for delay, token in ((18, UPDATE), (59, "04"*64), (60, "05"*64),
                             (61, "06"*64), (7200, "07"*64)):
            with self.subTest(delay=delay), patch.object(live.time, "time", return_value=ended+delay):
                result = self.update(grant, key, token)
                end = self.last("end",token)
                self.assertEqual(end["timestamp"], ended+delay)
                self.assertEqual(end["content-state"]["sentAt"], ended)
                self.assertEqual(end["dismissal-date"], ended+60)
                headers = self.web.post.call_args.kwargs["headers"]
                self.assertEqual(headers["apns-expiration"], str(ended+60) if delay < 60 else "0")
                if delay < 60:
                    self.assertEqual(end["alert"]["title"], "All Clear")
                else:
                    self.assertNotIn("alert", end)
                self.assertEqual(result, {"registered":True, "ended":True, "ended_at":ended})
                count = self.web.post.call_count
                self.assertEqual(self.update(grant, key, token), result)
                self.assertEqual(self.web.post.call_count, count)

    def test_immediate_clear_has_newer_sequence_and_exact_wall_time(self):
        now = int(time.time())
        with patch.object(live.time, "time", return_value=now):
            grant = self.enroll()["update_grant"]
            self.send()
            start = self.last("start", START)
            self.update(grant, start["attributes"]["key"])
            self.clear(TAG)
            end = self.last("end", UPDATE)
            self.assertGreater(end["timestamp"], start["timestamp"])
            self.assertEqual(end["content-state"]["sentAt"], now)
            self.assertEqual(end["dismissal-date"], now+60)

    def test_private_test_does_not_end_a_school_activity(self):
        proof = self.enroll()["update_grant"]
        self.send()
        key = self.last("start", START)["attributes"]["key"]
        self.update(proof, key)
        def send(kind):
            live.after_alert(PHONE,'user','session',live._digest(APNS),kind,'safety-test-'+str(uuid4()),private=True)
        send("urgent")
        aps = self.last("start",START)
        self.assertTrue(aps["attributes"]["isTest"])
        self.assertTrue(aps["alert"]["title"].startswith("TEST ONLY"))
        self.assertEqual(aps["stale-date"]-aps["timestamp"],120)
        test_key = aps["attributes"]["key"]
        self.assertNotEqual(test_key,key)
        self.update(proof,test_key,"05"*64)
        send("all_clear")
        end = self.last("end","05"*64)
        self.assertEqual(end["alert"]["title"], "TEST ONLY · All Clear")
        self.assertIn("No school alert was sent", end["alert"]["body"])
        self.assertFalse(self.update(proof,key)["ended"])
        self.assertEqual(self.web.post.call_count,3)

    def test_private_wake_pair_preserves_banners_and_adds_only_nested_activity_sounds(self):
        proof = self.enroll(ios_major=27)["update_grant"]
        self.db.execute("ALTER TABLE verifyd_identities ADD COLUMN handle_lower TEXT DEFAULT 'fixture'")
        self.db.execute("UPDATE verifyd_safety_native_devices SET ciphertext=? WHERE installation=?",
                        (live._seal(APNS), PHONE))
        self.db.commit()
        now = int(time.time())
        def request(kind):
            body = native.AppleTest(installation=PHONE, token_digest=live._digest(APNS), kind=kind)
            with patch.object(native, "_TEST_HANDLE", "fixture"):
                native._send_apple_test(body, ("user", "session"), str(uuid4()), time.monotonic()-15)
        with self.assertLogs(live.log, level="INFO") as logs:
            request("urgent")
            self.assertEqual(self.web.post.call_count, 2)
            start = self.web.post.call_args.kwargs["json"]["aps"]
            key = start["attributes"]["key"]
            self.assertTrue(start["attributes"]["isTest"])
            self.update(proof, key)
            with patch.object(live.time, "time", return_value=now+45):
                request("all_clear")
        self.assertEqual(self.web.post.call_count, 4)
        for i, event, sound, token in [(0, "start", "verifyd_emergency_v2.wav", START),
                                        (2, "end", "verifyd_all_clear.wav", UPDATE)]:
            banner, card = self.web.post.call_args_list[i:i+2]
            self.assertEqual(banner.kwargs["headers"]["apns-push-type"], "alert")
            self.assertEqual(banner.kwargs["json"]["verifyd_safety"]["type"], "remote_test")
            self.assertEqual(banner.kwargs["json"]["aps"]["sound"], sound)
            self.assertEqual(banner.kwargs["json"]["aps"]["interruption-level"], "time-sensitive")
            self.assertEqual(card.kwargs["headers"]["apns-push-type"], "liveactivity")
            self.assertEqual(card.kwargs["headers"]["apns-priority"], "10")
            self.assertTrue(card.args[0].endswith("/"+token))
            aps = card.kwargs["json"]["aps"]
            self.assertEqual(aps["event"], event)
            self.assertTrue(aps["alert"]["title"].startswith("TEST ONLY"))
            self.assertEqual(aps["alert"]["sound"], sound)
            self.assertNotIn("sound", aps)
            self.assertIn("private ActivityKit sound event="+event+" status=200 result=accepted", str(logs.output))
        self.assertEqual(aps["content-state"], {"phase":"all_clear", "sentAt":now+45})
        self.assertEqual(aps["dismissal-date"], now+105)
        # Rebinding on the same card must never replay the sound.
        with patch.object(live.time, "time", return_value=now+47):
            self.assertTrue(self.update(proof, key, "97"*64)["ended"])
            self.last("end", "97"*64)

    def test_private_sound_is_not_used_for_school_or_late_token(self):
        proof = self.enroll()["update_grant"]
        args = (PHONE, "user", "session", live._digest(APNS))
        live._process(*args, "urgent", TAG, False, time.monotonic(), test_sound="verifyd_emergency_v2.wav")
        school = self.last("start", START)["attributes"]["key"]
        self.update(proof, school)
        self.send("safety-test-"+str(uuid4()), private=True)
        test = self.last("start", START)["attributes"]["key"]
        live.after_alert(*args, "all_clear", "safety-test-"+str(uuid4()), private=True,
                         test_sound="verifyd_all_clear.wav")
        self.assertEqual(self.web.post.call_count, 2)
        self.assertTrue(self.update(proof, test, "06"*64)["ended"])
        self.last("end", "06"*64)
        self.assertFalse(self.status(proof, school)["ended"])
        self.clear(TAG)
        self.last("end", UPDATE)

    def test_multiple_private_cards_clear_without_extra_sounds(self):
        proof = self.enroll()["update_grant"]
        for token in ("06"*64, "07"*64):
            self.send("safety-test-"+str(uuid4()), private=True)
            self.update(proof, self.last("start",START)["attributes"]["key"], token)
        live.after_alert(PHONE, "user", "session", live._digest(APNS), "all_clear",
                         "safety-test-"+str(uuid4()), private=True, test_sound="verifyd_all_clear.wav")
        self.assertEqual(self.web.post.call_count, 4)
        for call in self.web.post.call_args_list[2:]:
            self.assertEqual(call.kwargs["json"]["aps"]["event"], "end")
            self.assertNotIn("sound", call.kwargs["json"]["aps"]["alert"])

    def test_private_token_after_clear_window_sends_only_final_cleanup(self):
        proof = self.enroll()["update_grant"]
        self.send("safety-test-"+str(uuid4()), private=True)
        test_key = self.last("start",START)["attributes"]["key"]
        self.send("safety-test-"+str(uuid4()), "all_clear", private=True)
        ended = self.db.execute("SELECT ended FROM verifyd_safety_activities").fetchone()["ended"]
        with patch.object(live.time, "time", return_value=ended+61):
            self.update(proof,test_key)
        end = self.last("end",UPDATE)
        self.assertNotIn("alert", end)
        self.assertEqual(end["dismissal-date"], ended+60)
        self.assertEqual(self.web.post.call_args.kwargs["headers"]["apns-expiration"], "0")

    def test_guard_wrong_auth_registration_rotation_and_opt_out(self):
        for args in [{"auth":None}, {"auth":None,"grant":"a"*64}, {"token_digest":"f"*64},
                     {"installation":OTHER}, {"start_token":APNS}]:
            with self.assertRaises(HTTPException):
                self.enroll(**args)
        with patch.dict(self.session,purpose="safety_apple_review_v1"), self.assertRaises(HTTPException):
            self.enroll()
        proof = self.enroll()["update_grant"]
        for args in [{"grant":"a"*64}, {"grant":proof,"installation":OTHER}, {"grant":proof,"start_token":""},
                     {"grant":proof,"token_digest":"b"*64}]:
            with self.assertRaises(HTTPException):
                self.enroll(auth=None,**args)
        self.assertEqual(self.enroll(auth=None,grant=proof,start_token="06"*64)["update_grant"],proof)
        self.send()
        self.last("start","06"*64)
        self.assertEqual(self.enroll(start_token=""),{"registered":False})
        with self.assertRaises(HTTPException):
            self.enroll(auth=None,grant=proof)
        self.send(TAG2)
        self.web.post.assert_called_once()

    def test_grant_cannot_cross_phones_and_tokens_cannot_be_reused(self):
        proof = self.enroll()["update_grant"]
        self.send()
        key = self.last("start",START)["attributes"]["key"]
        with patch.dict(self.session, session_id="other"):
            other = dict(installation=OTHER,token_digest=live._digest('aa'*32))
            with self.assertRaises(HTTPException):
                self.enroll(**other)
            second = self.enroll(**other,start_token="af"*64)["update_grant"]
        for grant, phone, secret, activity in [(proof,OTHER,UPDATE,key),(second,OTHER,UPDATE,key),
                 (None,PHONE,UPDATE,key),(proof,PHONE,UPDATE,str(uuid4())),(proof,PHONE,APNS,key),
                 (proof,PHONE,START,key),(proof,PHONE,"af"*64,key)]:
            with self.assertRaises(HTTPException):
                self.update(grant,activity,secret,phone)
        self.db.execute("UPDATE verifyd_voice_sessions SET revoked_at='now' WHERE session_id='session'")
        self.db.commit()
        with self.assertRaises(HTTPException):
            self.update(proof,key)
        self.send(TAG2)
        self.web.post.assert_called_once()

    def test_expired_disabled_revoked_or_altered_alerts_fail_closed(self):
        proof = self.enroll()["update_grant"]
        with patch.object(native, "enabled", return_value=False):
            with self.assertRaises(HTTPException):
                self.enroll()
            self.send()
        self.db.execute("UPDATE verifyd_safety_broadcast_recipients SET revoked_at='now'")
        self.send()
        self.db.execute("UPDATE verifyd_safety_broadcast_recipients SET revoked_at=NULL")
        self.db.execute("UPDATE verifyd_safety_broadcasts SET district_origin_id='drill'")
        self.send()
        self.db.execute("UPDATE verifyd_safety_broadcasts SET district_origin_id=NULL")
        self.web.post.assert_not_called()
        self.send()
        self.db.execute("UPDATE verifyd_safety_activities SET deadline=0")
        key = self.last('start',START)['attributes']['key']
        with self.assertRaises(HTTPException):
            self.update(proof,key)
        self.clear(TAG)
        self.db.execute("UPDATE verifyd_safety_native_devices SET digest='changed'")
        self.send(TAG2)
        self.web.post.assert_called_once()

    def test_scope_and_strict_payloads(self):
        for args in [{"ios_major":16},{"ios_major":"18"},{"target":OTHER},{"start_token":"a"*37},
                     {"start_token":"aa/aa"},{"start_token":"A"*64}]:
            with self.assertRaises(ValidationError):
                live.StartToken(**{**self.form,**args})
        with patch.object(live._workers, "submit") as worker:
            for category, tag in [("drill",TAG),("routine",TAG),("message",TAG),("urgent","other"),
                                  ("urgent","safety-test-"+str(uuid4()))]:
                live.after_alert(PHONE,"user","session",live._digest(APNS),category,tag)
            worker.assert_not_called()
            live.after_alert(PHONE,"user","session",live._digest(APNS),"urgent",TAG)
            worker.assert_called_once()
            worker.return_value.add_done_callback.call_args.args[0](None)
        self.web.post.assert_not_called()

    def test_failure_isolation_no_secret_logs(self):
        self.enroll()
        self.web.post.side_effect = httpx.ReadTimeout("synthetic-provider-" + START)
        with self.assertLogs(live.log,level="WARNING") as logs:
            self.send()
        self.assertNotIn(START,repr(logs.output))
        self.assertNotIn("synthetic-provider",repr(logs.output))
        self.web.post.assert_called_once()
