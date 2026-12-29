"""Standalone integration tests for Therapy scheduling and private in-app notices.

Use an isolated PostgreSQL instance on 127.0.0.1 with CALENDAR_TEST_PORT
(default 55492), CALENDAR_TEST_USER (default agent) and optional PGPASSWORD.
Run python tests/test_therapy_calendar_pg.py. All accounts and tasks are synthetic.
"""
import contextlib
import base64
import httpx
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import Mock, patch
import uuid

if __name__ != "__main__":
    raise unittest.SkipTest("Standalone test for a disposable local PostgreSQL cluster")

import psycopg2
from psycopg2.extras import RealDictCursor
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
SCHEMA = "therapy_test_" + uuid.uuid4().hex
CAL = "/trust-voice/calendar/therapy"
APPTS, ASSIGN, NOTICES = (CAL + "/" + name for name in ("appointments", "assignments", "notices"))
TASKS = "/trust-voice/therapy-practice/programs/prog/tasks"
PRACTICE_API = "/trust-voice/therapy-practice"
REGISTRATION_API = "/trust-voice/therapy-professionals"
FLAG = "VERIFYD_THERAPY_CALENDAR_ENABLED"
PRACTICE = "VERIFYD_CIRCLE_THERAPY_PRACTICE_ENABLED"

# Do not inherit a DSN, service, routing override or production connection settings.
for key in tuple(os.environ):
    if key.startswith("PG") and key != "PGPASSWORD":
        os.environ.pop(key)
os.environ.update({FLAG: "1", PRACTICE: "1", "VERIFYD_CIRCLE_THERAPY_PROFESSIONAL_IDS": "",
                   "VERIFYD_CIRCLE_THERAPY_REGISTRATION_ENABLED": "1",
                   "VERIFYD_CIRCLE_THERAPY_ADMIN_IDS": "reviewer"})


@contextlib.contextmanager
def db():
    conn = psycopg2.connect(host="127.0.0.1", hostaddr="127.0.0.1", dbname="postgres",
                            user=os.getenv("CALENDAR_TEST_USER", "agent"),
                            port=int(os.getenv("CALENDAR_TEST_PORT", "55492")),
                            connect_timeout=3, cursor_factory=RealDictCursor)
    try:
        with conn:
            conn.cursor().execute("SET search_path TO " + SCHEMA)
            yield conn
    finally:
        conn.close()


def stub(name, **entries):
    module = types.ModuleType(name)
    module.__dict__.update(entries)
    sys.modules[name] = module


def who(auth):
    if auth and auth.startswith("Bearer "):
        with db() as conn:
            cur = conn.cursor()
            cur.execute("SELECT * FROM verifyd_identities WHERE id=%s", (auth[7:],))
            user = cur.fetchone()
            if user:
                return user
    raise HTTPException(401)


blocked = set()
push = Mock(side_effect=AssertionError("Unexpected external notification"))
stub("database", get_db=db)
stub("trust_voice_messages", _identity_from_bearer=who)
stub("trust_voice_permissions", ensure_trust_circle_schema=lambda: None)
stub("trust_voice_blocking", identities_blocked=lambda a, b: (a, b) in blocked)
stub("trust_voice_push", notify_identity_push=push)

import trust_voice_therapy_professionals as registration
import trust_voice_therapy_practice as practice
import verifyd_therapy_calendar as cal
import trust_voice_therapy_calendar_native as native

DEVICES = "/trust-voice/therapy/calendar-native/devices"


def native_auth(auth, require_pilot):
    user = who(auth)
    return user, {"session_id": "s-" + user["id"], "purpose": "trust_voice_session"}


stub("trust_voice_native_calls", _auth=native_auth, configured=lambda: True,
     _token_cipher=lambda: types.SimpleNamespace(encrypt=base64.b64encode, decrypt=base64.b64decode),
     _provider_token=lambda: "mock-apns")
stub("trust_voice_android_calls", configured=lambda: True,
     _fcm_error_code=lambda response: "UNKNOWN", _access_token=lambda: "mock-fcm")


app = FastAPI()
app.include_router(registration.router)
app.include_router(practice.router)
app.include_router(cal.router)
client = TestClient(app)


def when(minutes):
    return (datetime.now(timezone.utc) + timedelta(minutes=minutes)).isoformat()


def fields(**changes):
    return {"request_id": str(uuid.uuid4()), "title": "Private appointment",
            "start_at": when(60), "reminder_minutes": 15, **changes}


class TherapyCalendarPG(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with db() as conn:
            cur = conn.cursor()
            cur.execute("CREATE SCHEMA " + SCHEMA)
            cur.execute("""CREATE TABLE verifyd_identities(
                id TEXT PRIMARY KEY, status TEXT, email_verified BOOLEAN)""")
            cur.execute("""CREATE TABLE verifyd_voice_sessions(
                session_id TEXT PRIMARY KEY, identity_id TEXT NOT NULL, revoked_at TEXT)""")
            for uid in ["therapist", "patient", "other", "second", "inactive", "educator", "reviewer"]:
                cur.execute("INSERT INTO verifyd_identities VALUES(%s,%s,TRUE)",
                            (uid, "inactive" if uid == "inactive" else "active"))
        cls.addClassCleanup(cls.remove_schema)
        registration._schema()
        practice._schema()
        cal.schema()
        with db() as conn:
            cur = conn.cursor()
            cur.execute("""INSERT INTO verifyd_therapy_programs(program_id,professional_id,title,focus)
                VALUES('prog','therapist','Practice','Fixture')""")
            cur.execute("""INSERT INTO verifyd_therapy_members(program_id,client_id)
                VALUES('prog','patient'),('prog','other')""")

    @staticmethod
    def remove_schema():
        with db() as conn:
            conn.cursor().execute("DROP SCHEMA " + SCHEMA + " CASCADE")

    def setUp(self):
        blocked.clear()
        push.reset_mock()
        self.addCleanup(push.assert_not_called)
        with db() as conn:
            cur = conn.cursor()
            cur.execute("""TRUNCATE verifyd_therapy_calendar_jobs, verifyd_therapy_tasks,
                verifyd_therapy_professional_applications, verifyd_therapy_professional_notices,
                verifyd_therapy_professional_decisions CASCADE""")
            cur.execute("DELETE FROM verifyd_therapy_programs WHERE program_id <> 'prog'")
            cur.execute("UPDATE verifyd_identities SET email_verified=TRUE WHERE id='educator'")
            cur.execute("""INSERT INTO verifyd_therapy_professional_applications
                (identity_id, display_name, professional_role, license_jurisdiction, licensing_board,
                 license_number, status, applicant_adult_attested_at, applicant_no_phi_ack_at)
                SELECT id, id, 'Occupational Therapist', 'Test', 'Test Board', 'TEST-001',
                    'approved', NOW(), NOW() FROM verifyd_identities WHERE id IN ('therapist','second')""")

    def request(self, method, path, user="patient", body=None, status=200):
        headers = {"Authorization": "Bearer " + user} if user else {}
        response = client.request(method, path, headers=headers, json=body)
        self.assertEqual(response.status_code, status, response.text)
        return response.json()

    def due(self, jid, *, overdue=False):
        # Keep the actual reminder ahead of the appointment. Move only the due
        # instant for normal tests. Simulate a long outage for the expiry test.
        with db() as conn:
            cur = conn.cursor()
            cur.execute("""UPDATE verifyd_therapy_calendar_jobs SET run_at=NOW()-interval '1 minute',
                  start_at=CASE WHEN %s THEN NOW()-interval '1 hour'
                                WHEN kind='assignment' THEN NOW()-interval '1 minute'
                                ELSE start_at END WHERE job_id=%s""", (overdue, jid))
            self.assertEqual(cur.rowcount, 1)
            cur.execute("""UPDATE verifyd_therapy_tasks t SET scheduled_release_at=j.run_at
                FROM verifyd_therapy_calendar_jobs j WHERE j.job_id=%s AND j.state='scheduled'
                AND t.task_id=j.task_id""", (jid,))

    def job(self, jid):
        with db() as conn:
            cur = conn.cursor()
            cur.execute("""SELECT state, (SELECT count(*) FROM verifyd_therapy_calendar_notices WHERE job_id=%s)
                AS notices FROM verifyd_therapy_calendar_jobs WHERE job_id=%s""", (jid, jid))
            record = cur.fetchone()
            return record["state"], record["notices"]

    def draft(self, tasks=TASKS, owner="therapist"):
        task = self.request("POST", tasks, owner, {
            "title": "Practice sample", "instructions": "Synthetic activity",
            "recipient_ids": ["patient"], "due_at": when(120)})
        self.assertEqual(task["status"], "draft")
        return task["task_id"], ASSIGN + "/" + task["task_id"] + "/schedule"

    def schedule(self, path, at=10):
        return self.request("PUT", path, "therapist", {"program_id": "prog", "release_at": when(at)})

    def educational_draft(self, owner="educator"):
        group = self.request("POST", PRACTICE_API + "/educational-programs", owner, {
            "title": "Reading exercises", "organizer_role": "Caregiver", "terms_version": "education-v1",
            "adult_attestation": True, "disclaimer_accepted": True})
        pid = group["program_id"]
        with db() as conn:
            conn.cursor().execute("""INSERT INTO verifyd_therapy_members(program_id,client_id)
                VALUES(%s,'patient'),(%s,'other')""", (pid, pid))
        tasks = PRACTICE_API + "/programs/" + pid + "/tasks"
        tid, path = self.draft(tasks, owner)
        return tasks, tid, path, {"program_id": pid, "release_at": when(20)}

    def apply_for_review(self):
        result = self.request("POST", REGISTRATION_API + "/apply", "educator", {
            "display_name": "Synthetic Applicant", "professional_role": "Occupational Therapist",
            "license_jurisdiction": "Test", "licensing_board": "Test Board", "license_number": "TEST-002",
            "adult_attestation": True, "no_patient_data_acknowledgment": True,
            "truthful_information_acknowledgment": True}, 202)
        self.assertEqual(result["status"], "pending")

    def native_setup(self):
        config = patch.dict(os.environ, {native.FLAG: "1", "VERIFYD_ANDROID_FIREBASE_PROJECT_ID": "test"})
        config.start()
        self.addCleanup(config.stop)
        # No provider credentials, real device tokens, or requests can escape this test.
        self.post = Mock(return_value=httpx.Response(200))
        transport = patch.object(httpx, "HTTPTransport",
                                 side_effect=lambda **kw: httpx.MockTransport(self.post))
        transport.start()
        self.addCleanup(transport.stop)
        native.schema()
        with db() as conn:
            cur = conn.cursor()
            cur.execute("TRUNCATE verifyd_therapy_calendar_bindings, verifyd_voice_sessions")
            cur.execute("""INSERT INTO verifyd_voice_sessions(session_id,identity_id)
                        SELECT 's-' || id,id FROM verifyd_identities""")

    def device(self, channel="fcm", **updates):
        return {"installation": str(uuid.uuid4()), "transport": channel, "app_id": native.BUNDLE,
                "token": uuid.uuid4().hex + uuid.uuid4().hex, "opted_in": True, "generation": 1,
                **updates}

    def release(self, assignment=False):
        if assignment:
            _, path = self.draft()
            job = self.schedule(path)
        else:
            job = self.request("POST", APPTS, body=fields())
        self.due(job["job_id"])
        cal.tick()
        self.assertEqual(self.job(job["job_id"]), ("released", 1))
        return job["job_id"]

    def test_native_enrollment_scope_and_ordering(self):
        self.native_setup()
        dev = self.device()
        path = DEVICES + "/" + dev["installation"] + "?generation="
        for change in ({"opted_in": False}, {"opted_in": 1}, {"generation": 0},
                       {"app_id": "com.verifyd.safety"}, {"identity_id": "other"},
                       {"transport": "voip"}, {"token": "x" * 36 + "/../abc"}):
            self.request("PUT", DEVICES, body={**dev, **change}, status=422)
        self.request("PUT", DEVICES, user=None, body=dev, status=401)
        self.request("PUT", DEVICES, user="inactive", body=dev, status=401)
        with patch.dict(os.environ, {native.FLAG: ""}):
            self.request("PUT", DEVICES, body=dev, status=404)
        with patch("trust_voice_native_calls._auth", return_value=(
                {"id": "patient", "status": "active"},
                {"purpose": "safety_apple_review_v1", "session_id": "s-patient"})):
            self.request("PUT", DEVICES, body=dev, status=401)
        first = self.request("PUT", DEVICES, body=dev)
        self.assertEqual(first["identity_id"], "patient")
        self.assertEqual(uuid.UUID(first["subscription_id"]).version, 4)
        self.assertNotIn(dev["token"], str(first))
        self.assertEqual(self.request("PUT", DEVICES, body=dev), first)
        dev["generation"] = 2
        self.assertEqual(self.request("PUT", DEVICES, body=dev), first)
        self.request("DELETE", path + "1", status=409)
        self.request("DELETE", path + "2", "other", status=409)
        with patch.dict(os.environ, {native.FLAG: "off"}):
            self.assertEqual(self.request("DELETE", path + "2"), {"registered": False})
        self.request("PUT", DEVICES, body=dev, status=409)
        self.request("DELETE", path + "3")
        self.request("PUT", DEVICES, body={**dev, "generation": 3}, status=409)
        dev["generation"] = 4
        second = self.request("PUT", DEVICES, body=dev)
        self.assertNotEqual(first["subscription_id"], second["subscription_id"])
        self.post.assert_not_called()

    def test_native_generic_reminders_each_platform_once(self):
        self.native_setup()
        targets = {}
        for channel in ("fcm", "apns-production"):
            device = self.device(channel)
            sub = self.request("PUT", DEVICES, body=device)
            targets[channel] = (device["token"], sub["subscription_id"])
        self.request("PUT", DEVICES, user="other", body=self.device())
        self.request("PUT", DEVICES, user="therapist", body=self.device())
        self.release()
        self.release(assignment=True)
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(lambda _: native.tick(), range(3)))
        native.tick()
        self.assertEqual(self.post.call_count, 4)
        seen = set()
        for call in self.post.call_args_list:
            request = call.args[0]
            body = json.loads(request.content)
            if request.url.host == "fcm.googleapis.com":
                channel = "fcm"
                message = body["message"]
                self.assertEqual(set(message), {"token", "android", "data"})
                self.assertEqual(message["token"], targets[channel][0])
                self.assertNotIn("notification", message["android"])
                self.assertEqual(message["android"]["restricted_package_name"], native.BUNDLE)
                self.assertEqual(message["android"]["priority"], "HIGH")
                data = message["data"]
            else:
                channel = "apns-production"
                self.assertEqual(str(request.url), "https://api.push.apple.com/3/device/" + targets[channel][0])
                self.assertEqual(request.headers["apns-topic"], native.BUNDLE)
                self.assertEqual(request.headers["apns-push-type"], "alert")
                self.assertEqual(request.headers["apns-collapse-id"], body["key"])
                self.assertEqual(request.headers["apns-expiration"], body["expires_at"])
                self.assertEqual(body.pop("aps")["alert"]["body"], native.BODIES[body["notice"]])
                data = body
            self.assertEqual(set(data), {"type", "notice", "key", "expires_at", "subscription_id"})
            self.assertEqual(data["type"], "therapy_calendar_notice")
            self.assertRegex(data["key"], r"^[a-f0-9]{64}$")
            self.assertEqual(data["subscription_id"], targets[channel][1])
            self.assertNotIn("Private appointment", request.content.decode())
            self.assertNotIn("Practice sample", request.content.decode())
            self.assertNotIn("patient", request.content.decode())
            seen.add((channel, data["notice"]))
        self.assertEqual(seen, {(channel, kind) for channel in targets for kind in native.BODIES})
        rows = self.request("GET", NOTICES)["notices"]
        self.assertEqual([row["push_state"] for row in rows], ["accepted", "accepted"])

    def test_native_no_backfill_signout_rotation_or_stale_delete(self):
        self.native_setup()
        self.release()
        device = self.device()
        first = self.request("PUT", DEVICES, body=device)
        native.tick()
        self.post.assert_not_called()
        self.release()
        native._reconcile()
        device.update(generation=2, token=uuid.uuid4().hex)
        second = self.request("PUT", DEVICES, body=device)
        self.assertNotEqual(first["subscription_id"], second["subscription_id"])
        native.tick()
        self.release()
        native._reconcile()
        device["generation"] = 3
        swap = self.request("PUT", DEVICES, "other", device)
        self.assertNotEqual(second["subscription_id"], swap["subscription_id"])
        self.request("PUT", DEVICES, body={**device, "generation": 2}, status=409)
        native.tick()
        self.post.assert_not_called()
        device["generation"] = 4
        self.request("PUT", DEVICES, body=device)
        self.release()
        native._reconcile()
        with db() as conn:
            conn.cursor().execute("UPDATE verifyd_voice_sessions SET revoked_at='now' WHERE identity_id='patient'")
        self.request("PUT", DEVICES, body=device, status=401)
        native.tick()
        self.post.assert_not_called()

    def test_native_recheck_after_claim(self):
        self.native_setup()
        device = self.device()
        self.request("PUT", DEVICES, body=device)
        appointment = self.release()
        native._reconcile()
        claim = native._claim()
        self.request("DELETE", APPTS + "/" + appointment)
        self.assertEqual(native._dispatch(claim, {}), ("revoked", 0))
        self.release(assignment=True)
        native._reconcile()
        blocked.add(("therapist", "patient"))
        native.tick()
        blocked.clear()
        self.release(assignment=True)
        native._reconcile()
        with db() as conn:
            conn.cursor().execute("DELETE FROM verifyd_therapy_task_recipients WHERE client_id='patient'")
        native.tick()
        self.release()
        native._reconcile()
        notice = self.request("GET", NOTICES)["notices"][0]
        self.request("POST", NOTICES + "/" + notice["notice_id"] + "/read")
        native.tick()
        self.release()
        native._reconcile()
        self.request("DELETE", DEVICES + "/" + device["installation"] + "?generation=1")
        native.tick()
        self.post.assert_not_called()

    def test_native_transient_retry_and_uncertain_no_resend(self):
        self.native_setup()
        self.request("PUT", DEVICES, body=self.device())
        self.release()
        self.post.side_effect = [httpx.Response(429, headers={"retry-after": "120"}),
                                 httpx.Response(200), httpx.ReadTimeout("synthetic")]
        native.tick()
        native.tick()
        self.assertEqual(self.post.call_count, 1)
        with db() as conn:
            cur = conn.cursor()
            cur.execute("""UPDATE verifyd_therapy_calendar_deliveries SET next_attempt=NOW()
                WHERE state='pending' AND next_attempt>NOW()+interval '95 seconds'""")
            self.assertEqual(cur.rowcount, 1)
        native.tick()
        self.release()
        native.tick()
        native.tick()
        self.assertEqual(self.post.call_count, 3)
        rows = self.request("GET", NOTICES)["notices"]
        self.assertEqual([row["push_state"] for row in rows], ["uncertain", "accepted"])

    def test_native_expiry_and_invalid_provider_token(self):
        self.native_setup()
        device = self.device("apns-production")
        self.request("PUT", DEVICES, body=device)
        self.release()
        native._reconcile()
        with db() as conn:
            conn.cursor().execute("""UPDATE verifyd_therapy_calendar_notices
                SET created_at=NOW()-interval '11 minutes'""")
        native.tick()
        self.post.assert_not_called()
        self.release()
        self.post.return_value = httpx.Response(410)
        native.tick()
        self.request("PUT", DEVICES, body=device, status=409)
        self.release()
        native.tick()
        self.assertEqual(self.post.call_count, 1)
        self.assertEqual(self.request("GET", NOTICES)["unread_count"], 3)

    def test_authentication_and_feature_switch(self):
        for path in (APPTS, ASSIGN, NOTICES):
            self.request("GET", path, None, status=401)
            self.request("GET", path, "inactive", status=401)
        self.request("POST", APPTS, None, fields(), 401)
        self.request("POST", NOTICES + "/unknown/read", None, {}, 401)
        self.request("GET", APPTS, "unknown", status=401)
        self.request("GET", "/trust-voice/calendar/safety/notices", status=404)
        jid = self.request("POST", APPTS, body=fields())["job_id"]
        self.due(jid)
        with patch.dict(os.environ, {FLAG: "0"}):
            for path in (APPTS, ASSIGN, NOTICES):
                self.request("GET", path, status=404)
            self.request("POST", APPTS, body=fields(), status=404)
            cal.tick()
            self.assertEqual(self.job(jid), ("scheduled", 0))

    def test_invalid_appointment_data_is_not_saved(self):
        for changes in ({"request_id": "bad"}, {"title": "  "}, {"reminder_minutes": 17},
                        {"start_at": when(-1)}, {"start_at": when(6)}, {"start_at": when(367*1440)},
                        {"start_at": when(60).split("+")[0]}, {"owner_id": "other"}):
            with self.subTest(**changes):
                self.request("POST", APPTS, body=fields(**changes), status=422)
        self.assertEqual(self.request("GET", APPTS)["events"], [])

    def test_dashboard_health_and_educational_group_do_not_grant_therapist_access(self):
        health = "/trust-voice/therapy-practice/health"
        self.request("GET", health, None, status=401)
        status = self.request("GET", health, "therapist")
        self.assertTrue(status["enabled"] and status["professional_can_manage"])
        teacher = self.request("GET", health, "educator")
        self.assertTrue(teacher["educational_can_create"])
        self.assertFalse(teacher["professional_can_manage"])
        self.assertEqual(self.request("GET", ASSIGN, "educator")["events"], [])
        self.request("POST", PRACTICE_API + "/programs", "educator", {"title": "Restricted"}, 403)
        terms = {"title": "Educational", "organizer_role": "Caregiver", "terms_version": "education-v1",
                 "adult_attestation": True, "disclaimer_accepted": True}
        for invalid in ({"adult_attestation": False}, {"disclaimer_accepted": False},
                        {"terms_version": "invalid"}):
            self.request("POST", PRACTICE_API + "/educational-programs", "educator",
                         {**terms, **invalid}, 422)
        _, path = self.draft()
        body = {"program_id": "prog", "release_at": when(20)}
        self.request("PUT", path, "educator", body, 404)

    def test_pending_review_allows_own_exercises_without_professional_status(self):
        tasks, tid, path, body = self.educational_draft()
        self.apply_for_review()
        self.assertFalse(self.request("GET", PRACTICE_API + "/health", "educator")["professional_can_manage"])
        self.request("POST", PRACTICE_API + "/programs", "educator", {"title": "Restricted"}, 403)
        self.request("PUT", path, "therapist", body, 404)
        self.request("PUT", path, "other", body, 404)
        jid = self.request("PUT", path, "educator", body)["job_id"]
        self.assertEqual([r["task_id"] for r in self.request("GET", ASSIGN, "educator")["events"]], [tid])
        self.assertEqual(self.request("GET", ASSIGN, "therapist")["events"], [])
        self.assertEqual(self.request("GET", ASSIGN, "patient")["events"], [])
        self.assertEqual(self.request("GET", tasks)["tasks"], [])
        self.assertEqual(self.request("GET", NOTICES)["notices"], [])
        self.due(jid)
        cal.tick()
        cal.tick()
        self.assertEqual(self.job(jid), ("released", 1))
        self.assertEqual([t["task_id"] for t in self.request("GET", tasks)["tasks"]], [tid])
        self.assertEqual([n["task_id"] for n in self.request("GET", NOTICES)["notices"]], [tid])
        self.assertEqual(self.request("GET", tasks, "other")["tasks"], [])
        self.assertEqual(self.request("GET", NOTICES, "other")["notices"], [])
        self.assertEqual(registration.professional_status("educator"), "pending")

    def test_educational_schedule_can_be_changed_and_cancelled_by_owner_only(self):
        for owner in ("educator", "therapist"):
            with self.subTest(owner=owner):
                tasks, _, path, body = self.educational_draft(owner)
                jid = self.request("PUT", path, owner, body)["job_id"]
                body["release_at"] = when(40)
                self.assertEqual(self.request("PUT", path, owner, body)["job_id"], jid)
                self.request("DELETE", path, "other", status=409)
                self.assertTrue(self.request("DELETE", path, owner)["cancelled"])
                self.due(jid)
                cal.tick()
                self.assertEqual(self.job(jid), ("cancelled", 0))
                task, = self.request("GET", tasks, owner)["tasks"]
                self.assertEqual(task["status"], "draft")
                self.assertIsNone(task["scheduled_release_at"])

    def test_educational_suspension_prevents_changes_and_release(self):
        _, _, path, body = self.educational_draft()
        jid = self.request("PUT", path, "educator", body)["job_id"]
        with db() as conn:
            conn.cursor().execute("""UPDATE verifyd_therapy_educational_groups SET suspended=TRUE
                WHERE program_id=%s""", (body["program_id"],))
        self.assertEqual(self.request("GET", ASSIGN, "educator")["events"], [])
        self.request("PUT", path, "educator", body, 404)
        self.due(jid)
        cal.tick()
        self.assertEqual(self.job(jid), ("blocked", 0))

    def test_educational_rejection_and_loss_of_email_verification_block_release(self):
        for reason in ("unverified", "rejected"):
            with self.subTest(reason=reason):
                _, _, path, body = self.educational_draft()
                jid = self.request("PUT", path, "educator", body)["job_id"]
                if reason == "unverified":
                    with db() as conn:
                        conn.cursor().execute("UPDATE verifyd_identities SET email_verified=FALSE WHERE id='educator'")
                else:
                    self.apply_for_review()
                    self.request("POST", REGISTRATION_API + "/admin/applications/educator/decision",
                                 "reviewer", {"action": "reject", "reason": "Test rejection"})
                self.request("GET", ASSIGN, "educator", status=403)
                self.request("PUT", path, "educator", body, 404)
                self.due(jid)
                cal.tick()
                self.assertEqual(self.job(jid), ("blocked", 0))
                self.assertEqual(self.request("GET", NOTICES)["notices"], [])
                with db() as conn:
                    conn.cursor().execute("UPDATE verifyd_identities SET email_verified=TRUE WHERE id='educator'")

    def test_appointment_replay_conflict_and_cross_account_isolation(self):
        start = datetime.now(timezone(timedelta(hours=-5))) + timedelta(hours=1)
        body = fields(start_at=start.isoformat())
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: self.request("POST", APPTS, body=body), range(2)))
        jid = "appointment_" + uuid.UUID(body["request_id"]).hex
        self.assertEqual([x["job_id"] for x in results], [jid, jid])
        self.assertEqual(datetime.fromisoformat(results[0]["start_at"]), start)
        self.assertEqual(datetime.fromisoformat(results[0]["run_at"]), start - timedelta(minutes=15))
        self.request("POST", APPTS, body={**body, "title": "Changed"}, status=409)
        self.request("POST", APPTS, "other", body, 409)
        self.request("PUT", APPTS + "/" + jid, "other", body, 409)
        self.request("DELETE", APPTS + "/" + jid, "other", status=409)
        self.assertEqual(self.request("GET", APPTS, "other")["events"], [])
        self.assertEqual(self.request("GET", APPTS, "therapist")["events"], [])
        self.assertEqual([r["title"] for r in self.request("GET", APPTS)["events"]], [body["title"]])

    def test_edit_cancel_and_expiry(self):
        body = fields()
        jid = self.request("POST", APPTS, body=body)["job_id"]
        route = APPTS + "/" + jid
        self.request("PUT", route, body=fields(), status=409)
        revised = {**body, "title": "Changed", "start_at": when(90), "reminder_minutes": 30}
        saved = self.request("PUT", route, body=revised)
        self.assertEqual(saved["title"], revised["title"])
        self.assertEqual(datetime.fromisoformat(saved["run_at"]),
                         datetime.fromisoformat(revised["start_at"]) - timedelta(minutes=30))
        self.assertTrue(self.request("DELETE", route)["cancelled"])
        self.request("POST", APPTS, body=revised, status=409)
        self.request("PUT", route, body=revised, status=409)
        expired = self.request("POST", APPTS, body=fields())["job_id"]
        self.due(expired, overdue=True)
        self.due(jid)
        cal.tick()
        self.assertEqual(self.job(jid), ("cancelled", 0))
        self.assertEqual(self.job(expired), ("expired", 0))
        self.assertEqual(self.request("GET", NOTICES)["notices"], [])

    def test_quota_does_not_block_exact_replay_or_another_owner(self):
        body = fields()
        jid = self.request("POST", APPTS, body=body)["job_id"]
        with db() as conn:
            conn.cursor().execute("""INSERT INTO verifyd_therapy_calendar_jobs
                (job_id,kind,owner_id,title,start_at,run_at,reminder_minutes)
                SELECT 'fixture_' || n,'appointment','patient','Sample',
                       NOW()+interval '2 hours',NOW()+interval '2 hours',0
                FROM generate_series(1,199) AS n""")
        self.request("POST", APPTS, body=fields(), status=429)
        self.assertEqual(self.request("POST", APPTS, body=body)["job_id"], jid)
        self.assertEqual(len(self.request("GET", APPTS)["events"]), 200)
        self.request("POST", APPTS, "other", fields())

    def test_private_reminder_and_idempotent_read_without_practice(self):
        with patch.dict(os.environ, {PRACTICE: "0"}):
            jid = self.request("POST", APPTS, body=fields())["job_id"]
            cal.tick()
            self.assertEqual(self.job(jid), ("scheduled", 0))
            self.due(jid)
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(lambda _: cal.tick(), range(2)))
            self.assertEqual(self.job(jid), ("released", 1))
            inbox = self.request("GET", NOTICES)
            self.assertEqual(inbox["unread_count"], 1)
            notice, = inbox["notices"]
            self.assertEqual(notice["job_id"], jid)
            self.assertEqual(notice["push_state"], "unavailable")
            self.assertEqual(self.request("GET", NOTICES, "other")["notices"], [])
            path = NOTICES + "/" + notice["notice_id"] + "/read"
            self.request("POST", path, "other", {}, 404)
            self.assertEqual(self.request("GET", NOTICES)["unread_count"], 1)
            self.assertTrue(self.request("POST", path, body={})["read"])
            stamp = self.request("GET", NOTICES)["notices"][0]["read_at"]
            self.assertTrue(stamp)
            self.request("POST", path, body={})
            inbox = self.request("GET", NOTICES)
            self.assertEqual(inbox["unread_count"], 0)
            self.assertEqual(inbox["notices"][0]["read_at"], stamp)
            self.request("DELETE", APPTS + "/" + jid)
            self.assertEqual(self.request("GET", NOTICES)["notices"], [])

    def test_assignment_authority_and_invalid_release(self):
        _, path = self.draft()
        body = {"program_id": "prog", "release_at": when(20)}
        self.request("PUT", path, None, body, 401)
        self.request("PUT", path, "patient", body, 404)
        self.request("PUT", path, "second", body, 404)
        for at in (-1, 150):
            self.request("PUT", path, "therapist", {**body, "release_at": when(at)}, 422)
        blocked.add(("therapist", "patient"))
        self.request("PUT", path, "therapist", body, 409)
        self.assertEqual(self.request("GET", ASSIGN, "therapist")["events"], [])
        self.assertEqual(self.request("GET", TASKS, "therapist")["tasks"][0]["status"], "draft")

    def test_assignment_release_is_private_until_due_and_targets_only_selected_member(self):
        tid, path = self.draft()
        jid = self.schedule(path)["job_id"]
        self.assertEqual(self.schedule(path, at=30)["job_id"], jid)
        self.assertEqual([r["task_id"] for r in self.request("GET", ASSIGN, "therapist")["events"]], [tid])
        self.assertEqual(self.request("GET", ASSIGN, "second")["events"], [])
        self.request("POST", TASKS + "/" + tid + "/publish", "therapist", status=409)
        cal.tick()
        self.assertEqual(self.request("GET", TASKS)["tasks"], [])
        self.assertEqual(self.request("GET", NOTICES)["notices"], [])
        self.due(jid)
        cal.tick()
        cal.tick()
        self.assertEqual(self.job(jid), ("released", 1))
        self.assertEqual([r["task_id"] for r in self.request("GET", TASKS)["tasks"]], [tid])
        self.assertEqual([r["task_id"] for r in self.request("GET", NOTICES)["notices"]], [tid])
        self.assertEqual(self.request("GET", TASKS, "other")["tasks"], [])
        self.assertEqual(self.request("GET", NOTICES, "other")["notices"], [])
        blocked.add(("therapist", "patient"))
        self.assertEqual(self.request("GET", NOTICES)["notices"], [])

    def test_assignment_cancel_and_revoked_permission(self):
        _, path = self.draft()
        jid = self.schedule(path)["job_id"]
        self.request("DELETE", path, "second", status=409)
        self.assertTrue(self.request("DELETE", path, "therapist")["cancelled"])
        self.due(jid)
        cal.tick()
        self.assertEqual(self.job(jid), ("cancelled", 0))
        task, = self.request("GET", TASKS, "therapist")["tasks"]
        self.assertEqual(task["status"], "draft")
        self.assertIsNone(task["scheduled_release_at"])
        self.assertEqual(self.schedule(path)["job_id"], jid)
        self.request("POST", REGISTRATION_API + "/admin/applications/therapist/decision",
                     "reviewer", {"action": "revoke", "reason": "Synthetic revocation"})
        self.due(jid)
        cal.tick()
        self.assertEqual(self.job(jid), ("blocked", 0))
        self.assertEqual(self.request("GET", NOTICES)["notices"], [])

    def test_inactive_therapist_cannot_release_even_when_still_approved(self):
        _, path = self.draft()
        jid = self.schedule(path)["job_id"]
        self.due(jid)
        with db() as conn:
            conn.cursor().execute("UPDATE verifyd_identities SET status='inactive' WHERE id='therapist'")
        try:
            cal.tick()
            self.assertEqual(self.job(jid), ("blocked", 0))
        finally:
            with db() as conn:
                conn.cursor().execute("UPDATE verifyd_identities SET status='active' WHERE id='therapist'")
        self.assertEqual(self.request("GET", TASKS)["tasks"], [])

    def test_notice_write_failure_rolls_back_publication_and_can_recover(self):
        _, path = self.draft()
        jid = self.schedule(path)["job_id"]
        self.due(jid)
        # Exercise a real transaction failure in the disposable schema only.
        with db() as conn:
            conn.cursor().execute("""ALTER TABLE verifyd_therapy_calendar_notices
                ADD CONSTRAINT test_notice_outage CHECK (false)""")
        try:
            cal.tick()
            self.assertEqual(self.job(jid), ("scheduled", 0))
            self.assertEqual(self.request("GET", TASKS)["tasks"], [])
        finally:
            with db() as conn:
                conn.cursor().execute("""ALTER TABLE verifyd_therapy_calendar_notices
                    DROP CONSTRAINT test_notice_outage""")
        cal.tick()
        self.assertEqual(self.job(jid), ("released", 1))
        self.assertEqual(len(self.request("GET", TASKS)["tasks"]), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
