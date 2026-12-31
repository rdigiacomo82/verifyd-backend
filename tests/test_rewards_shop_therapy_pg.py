"""Real Therapy award producer -> real rank ledger -> real rewards shop routes.
Runs only as a standalone process against the isolated loopback CI PostgreSQL
server. All identities, tokens, assignments, feedback and dates are fictional.
No production DSN, live accounts, clinical data, push delivery or external APIs.
"""
import contextlib
import os
import sys
import types
import unittest
import uuid
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

if __name__ != "__main__":
    raise unittest.SkipTest("Standalone disposable Therapy/rewards integration")

from cryptography.fernet import Fernet
import psycopg2
from psycopg2.extras import RealDictCursor
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for key in list(os.environ):
    if key.startswith("PG") and key != "PGPASSWORD":
        os.environ.pop(key)
    if key.startswith("NOVA_"):
        os.environ.pop(key)
SCHEMA = "therapy_rewards_test_" + uuid.uuid4().hex
PRO, LEARNER, OTHER, STRANGER = "demo-professional", "demo-adult-learner", "demo-other-adult", "demo-outsider"
PRACTICE, RANK, SHOP, STUDIO = "/trust-voice/therapy-practice", "/trust-voice/ranks", "/trust-voice/ranks/shop", "/trust-voice/therapy-achievements"

def connect():
    return psycopg2.connect(host="127.0.0.1", hostaddr="127.0.0.1", dbname="postgres",
        user=os.getenv("SHOP_TEST_USER", "postgres"), port=int(os.getenv("SHOP_TEST_PORT", "55493")),
        connect_timeout=3, cursor_factory=RealDictCursor)

@contextlib.contextmanager
def db():
    connection = connect()
    try:
        with connection:
            connection.cursor().execute("SET search_path TO " + SCHEMA)
            yield connection
    finally:
        connection.close()

def stub(name, **kwargs):
    module = types.ModuleType(name)
    module.__dict__.update(kwargs)
    sys.modules[name] = module

def identity(user):
    with db() as conn:
        cur = conn.cursor()
        cur.execute("SELECT * FROM verifyd_identities WHERE id=%s", (user,))
        return cur.fetchone()

def token(value):
    if value not in (PRO, LEARNER, OTHER, STRANGER):
        raise HTTPException(401, detail={"error": "synthetic_session_required"})
    return {"identity_id": value, "purpose": "trust_voice_session", "session_id": "synthetic-test-session"}

def auth(header):
    if not header or not header.startswith("Bearer "):
        raise HTTPException(401, detail={"error": "synthetic_session_required"})
    result = identity(token(header.split(" ", 1)[1])["identity_id"])
    if not result or result["status"] != "active":
        raise HTTPException(401, detail={"error": "synthetic_session_required"})
    return result

def trust_schema():
    with db() as conn:
        conn.cursor().execute("""CREATE TABLE IF NOT EXISTS verifyd_trust_circle_members (
            owner_identity_id TEXT NOT NULL, member_identity_id TEXT NOT NULL,
            contact_type TEXT NOT NULL DEFAULT 'person', display_label TEXT NOT NULL DEFAULT '',
            sort_order INTEGER NOT NULL DEFAULT 0, created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            PRIMARY KEY(owner_identity_id,member_identity_id))""")

# Only boundary infrastructure is replaced; actual application route handlers,
# database schemas, award generation, approval and wallet rules are imported.
stub("database", get_db=db)
stub("trust_voice_messages", _identity_from_bearer=auth)
stub("trust_voice_signaling", _identity_by_id=identity, _verify_token=token)
stub("trust_voice_permissions", ensure_trust_circle_schema=trust_schema)
stub("trust_voice_blocking", identities_blocked=lambda *_: False)
os.environ.update({
    "VERIFYD_CIRCLE_RANKING_ENABLED": "1",
    "VERIFYD_CIRCLE_THERAPY_PRACTICE_ENABLED": "1",
    "VERIFYD_CIRCLE_THERAPY_RANK_ENABLED": "1",
    "VERIFYD_CIRCLE_THERAPY_REGISTRATION_ENABLED": "0",
    "VERIFYD_CIRCLE_THERAPY_PROFESSIONAL_IDS": PRO,
    "VERIFYD_REWARDS_SHOP_ENABLED": "1",
    "VERIFYD_REWARDS_SHOP_PUBLIC_ENABLED": "0",
    "VERIFYD_REWARDS_SHOP_ADMIN_IDS": PRO,
    "VERIFYD_REWARDS_SHOP_PILOT_IDS": LEARNER + "," + OTHER,
    "VERIFYD_REWARDS_CHAMPION_ENABLED": "1",
    "VERIFYD_REWARDS_CHAMPION_THERAPY_PILOT_ENABLED": "0",
})
import trust_voice_ranks as rank
import trust_voice_therapy_achievements as studio
import trust_voice_therapy_practice as practice
import verifyd_rewards_shop as shop
TEST_SHIPPING={"recipient":"Fictional Adult","address1":"123 Demo Lane","address2":"","city":"Example","state":"NY","postal_code":"11700","country":"US"}
os.environ.update({shop.SHIPPING_FLAG:"1",shop.SHIPPING_KEY:Fernet.generate_key().decode(),shop.ALERT_FLAG:"0"})


app = FastAPI()
app.include_router(rank.router)
app.include_router(practice.router)
app.include_router(studio.router)

class TherapyRewardsIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        conn = connect()
        try:
            with conn:
                cur = conn.cursor()
                cur.execute("CREATE SCHEMA " + SCHEMA)
                cur.execute("SET search_path TO " + SCHEMA)
                cur.execute("""CREATE TABLE verifyd_identities(id TEXT PRIMARY KEY, handle TEXT,
                    status TEXT NOT NULL DEFAULT 'active',email_verified BOOLEAN NOT NULL DEFAULT TRUE)""")
                for user in (PRO, LEARNER, OTHER, STRANGER):
                    cur.execute("INSERT INTO verifyd_identities(id,handle) VALUES(%s,%s)", (user, user))
                cur.execute("SELECT date_trunc('week',NOW() AT TIME ZONE 'America/New_York')::date AS monday")
                cls.monday = cur.fetchone()["monday"]
        finally:
            conn.close()
        cls.start = cls.monday - timedelta(weeks=3)
        os.environ[shop.CHAMPION_START] = cls.start.isoformat()
        practice._schema()
        shop.schema()
        studio._schema()
        with db() as conn:
            conn.cursor().execute("INSERT INTO verifyd_trust_circle_members(owner_identity_id,member_identity_id) VALUES(%s,%s)", (PRO, LEARNER))

    @classmethod
    def tearDownClass(cls):
        conn = connect()
        try:
            with conn:
                conn.cursor().execute("DROP SCHEMA " + SCHEMA + " CASCADE")
        finally:
            conn.close()

    def call(self, method, path, user=None, payload=None, status=200):
        with TestClient(app) as client:
            kwargs = {"headers": {"Authorization": "Bearer " + user}} if user else {}
            if payload is not None:
                kwargs["json"] = payload
            response = client.request(method, path, **kwargs)
        self.assertEqual(response.status_code, status, response.text)
        return response.json()

    def me(self, user=LEARNER):
        return self.call("GET", SHOP + "/me", user)

    def assignment(self, program, number, points=5):
        payload = {"title": "Fictional sorting practice " + str(number),
                   "instructions": "Sort three fictional colored shapes. This is optional nonclinical practice.",
                   "mode": "choices", "activities": [], "recipient_ids": [LEARNER], "rank_points": points}
        task = self.call("POST", PRACTICE + f"/programs/{program}/tasks", PRO, payload)["task_id"]
        return f"{PRACTICE}/programs/{program}/tasks/{task}", task

    def synthetic_award(self, cur, user, challenge, evidence, points, kind, day):
        cur.execute("""INSERT INTO verifyd_circle_rank_awards
            (award_id,identity_id,challenge_id,kind,points,evidence_ref,created_at)
            VALUES(%s,%s,%s,%s,%s,%s,%s::date::timestamp AT TIME ZONE 'America/New_York')""",
            (str(uuid.uuid4()), user, challenge, kind, points, evidence, day))

    @patch.object(shop.credits, "TODAY", "date_trunc('week',NOW() AT TIME ZONE 'America/New_York')::date")
    def test_verified_therapy_review_to_wallet_and_champion(self):
        # Simulate Monday even on a weekend CI run.
        # Both the current adult-only restriction and real route permissions.
        health = self.call("GET", PRACTICE + "/health", PRO)
        self.assertTrue(health["adult_only"])
        self.assertTrue(health["professional_can_manage"])
        self.assertFalse(self.call("GET", PRACTICE + "/health", LEARNER)["professional_can_manage"])
        self.call("GET", SHOP + "/me", status=401)
        self.call("GET", SHOP + "/me", STRANGER, status=403)
        self.call("POST", PRACTICE + "/programs", OTHER, {"title": "Unauthorized demo"}, status=403)
        program = self.call("POST", PRACTICE + "/programs", PRO, {"title": "Fictional nonclinical practice"})["program_id"]
        invitation = self.call("POST", PRACTICE + f"/programs/{program}/invitations", PRO,
                               {"client_ids": [LEARNER]})["invitation_ids"][0]
        self.call("POST", PRACTICE + f"/invitations/{invitation}/accept", OTHER,
                  {"adult_attestation": True}, status=404)
        self.call("POST", PRACTICE + f"/invitations/{invitation}/accept", LEARNER,
                  {"adult_attestation": False}, status=422)
        self.call("POST", PRACTICE + f"/invitations/{invitation}/accept", LEARNER, {"adult_attestation": True})

        earned_tasks = []
        for i in range(4):
            path, task = self.assignment(program, i)
            earned_tasks.append(task)
            # Draft not accessible; submitting does not credit points.
            self.call("PUT", path + "/my-response", LEARNER, {"action": "submit", "response": "synthetic shapes"}, status=404)
            self.call("POST", path + "/publish", PRO)
            self.call("PUT", path + "/my-response", OTHER, {"action": "submit", "response": "not assigned"}, status=404)
            self.call("PUT", path + "/my-response", LEARNER, {"action": "save", "response": "fictional draft"})
            self.assertEqual(self.me()["balance"]["rank_points"], i * 5)
            self.call("PUT", path + "/my-response", LEARNER, {"action": "submit", "response": "synthetic shapes"})
            self.assertEqual(self.me()["balance"]["rank_points"], i * 5)
            review_path = path + f"/responses/{LEARNER}/review"
            self.call("POST", review_path, OTHER, {"feedback": "unauthorized"}, status=403)
            res = self.call("POST", review_path, PRO, {"feedback": "Fictional optional exercise reviewed",
                                                      "rank_points": 999})
            self.assertEqual(res["trust_rank_points_added"], 5)
            self.assertFalse(res["clinical_grade"])
            self.assertEqual(self.me()["balance"]["rank_points"], (i + 1) * 5)
            self.call("POST", review_path, PRO, {"feedback": "duplicate attempt"}, status=409)
            self.assertEqual(self.me()["balance"]["rank_points"], (i + 1) * 5)

        # A zero-credit completion gets no reward or assignment credit.
        path, _ = self.assignment(program, 4, 0)
        self.call("POST", path + "/publish", PRO)
        self.call("PUT", path + "/my-response", LEARNER, {"action": "submit", "response": "fictional"})
        reviewed = self.call("POST", path + f"/responses/{LEARNER}/review", PRO, {"feedback": "fictional review"})
        self.assertEqual(reviewed["trust_rank_points_added"], 0)
        self.assertEqual(self.me()["balance"]["rank_points"], 20)

        # Actual original Studio participation awards remain base rank points,
        # but not the assignment-review evidence needed for Champion.
        session = self.call("POST", STUDIO + "/sessions", LEARNER,
                            {"activity_ids": ["compass"], "level": "gentle", "rounds": 1}, status=201)
        result = self.call("POST", STUDIO + f"/sessions/{session['session_id']}/step", LEARNER,
                           {"activity_id": "compass", "step_index": 0, "action": "completed",
                            "step_token": session["step_token"]})
        self.assertEqual(result["points_added"], 0)
        self.assertEqual(result["points_pending"], 10)
        self.assertEqual(self.me()["balance"]["pending_points"], 0)
        self.assertEqual(self.me()["balance"]["rank_points"], 20)
        self.assertEqual(self.me()["champion"]["qualifying_weeks"], 0)

        # Move ONLY synthetic ledger timestamps in our isolated schema to
        # simulate finished weeks; no live historical backfill.
        week = self.monday - timedelta(weeks=1)
        unrelated_week = self.monday - timedelta(weeks=2)
        with db() as conn:
            cur = conn.cursor()
            cur.execute("""SELECT challenge_id,points,evidence_ref FROM verifyd_circle_rank_awards
                WHERE identity_id=%s AND challenge_id LIKE 'therapy:practice:%%'""", (LEARNER,))
            actual = cur.fetchall()
            self.assertEqual(len(actual), 4)
            self.assertTrue(all(r["points"] == 5 and r["evidence_ref"] ==
                "practice-review:" + r["challenge_id"].split(":")[-1] + ":" + LEARNER for r in actual))
            self.assertEqual({r["challenge_id"].split(":")[-1] for r in actual}, set(earned_tasks))
            cur.execute("""UPDATE verifyd_circle_rank_awards SET created_at=%s::date::timestamp AT TIME ZONE 'America/New_York'
                WHERE identity_id=%s AND challenge_id LIKE 'therapy:practice:%%'""", (week, LEARNER))
            cur.execute("""UPDATE verifyd_circle_rank_awards SET created_at=%s::date::timestamp AT TIME ZONE 'America/New_York'
                WHERE identity_id=%s AND challenge_id LIKE 'therapy:studio:%%'""", (unrelated_week, LEARNER))
            for i in range(2):
                self.synthetic_award(cur, LEARNER, f"classroom:fixture-{i}", f"classroom-review:fixture-{i}:{LEARNER}", 3, "challenge", unrelated_week)
            mismatch = str(uuid.uuid4())
            self.synthetic_award(cur, LEARNER, "therapy:practice:" + mismatch,
                "practice-review:" + mismatch + ":" + OTHER, 5, "challenge", unrelated_week)
            excessive = str(uuid.uuid4())
            self.synthetic_award(cur, LEARNER, "therapy:practice:" + excessive,
                "practice-review:" + excessive + ":" + LEARNER, 6, "challenge", unrelated_week)
        self.assertEqual(self.me()["champion"]["qualifying_weeks"], 0)

        with patch.dict(os.environ,{shop.THERAPY_CHAMPION_PILOT_FLAG:"1",shop.PUBLIC:"1"}):
            no_public = self.me()
            self.assertFalse(no_public["champion"]["therapy_practice_pilot"])
            self.assertEqual(no_public["champion"]["qualifying_weeks"], 0)
        with patch.dict(os.environ,{shop.THERAPY_CHAMPION_PILOT_FLAG:"1"}):
            first = self.me()
            self.assertTrue(first["champion"]["therapy_practice_pilot"])
            self.assertEqual(first["champion"]["qualifying_weeks"], 1)
            self.assertEqual(first["champion"]["stretch_weeks"], 1)
            self.assertEqual(first["balance"]["shop_bonus_points"], 0)
            self.assertEqual(first["balance"]["shop_bonus_pending"], 160)
            self.assertEqual(first["balance"]["pending_points"], 160)
            self.assertEqual(first["balance"]["credited_today"], 20)
            self.assertFalse(first["champion"]["unlocked"])
            self.assertEqual(self.me()["balance"], first["balance"])
            self.assertEqual(self.me(OTHER)["balance"]["points_earned"], 0)
            catalog = self.call("GET", SHOP + "/catalog", LEARNER)
            self.assertEqual(catalog["balance"], first["balance"])
            self.assertTrue(all(not p["available"] for p in catalog["products"] if p["premium"]))
            public_rank = self.call("GET", RANK + "/public/" + LEARNER)
            for output in (first, catalog, public_rank):
                self.assertNotIn("Fictional sorting practice", str(output))
                self.assertNotIn("Fictional optional exercise reviewed", str(output))
                self.assertFalse(any(task in str(output) for task in earned_tasks))

            # Shared wallet: ordinary stock can be reserved once and refunded
            # without removing original rank awards or Champion week credits.
            with db() as conn:
                conn.cursor().execute("""UPDATE verifyd_shop_inventory SET stock=1,enabled=TRUE,
                    landed_cents=100,approved_image='/static/rewards-shop/synthetic.jpg' WHERE sku='pencils'""")
            # Fund checkout with legacy reviewed rank awards. Pending
            # points cannot pay for even part of the order.
            with db() as conn:
                cur=conn.cursor()
                for i in range(40):
                    self.synthetic_award(cur, LEARNER, f"classroom:extra-{i}", f"classroom-review:extra-{i}:{LEARNER}", 5, "challenge", self.start - timedelta(days=1))
            first=self.me()
            request = {"request_key": str(uuid.uuid4()), "items": [{"sku": "pencils", "quantity": 1}],"shipping":TEST_SHIPPING}
            receipt = self.call("POST", SHOP + "/requests", LEARNER, request, status=202)
            rid = receipt["request"]["request_id"]
            self.assertEqual(receipt["balance"]["points_reserved"], 200)
            self.assertEqual(receipt["balance"]["points_available"], first["balance"]["points_available"] - 200)
            replay = self.call("POST", SHOP + "/requests", LEARNER, request, status=202)
            self.assertEqual(replay["request"]["request_id"], rid)
            self.call("POST", SHOP + f"/requests/{rid}/cancel", OTHER, status=404)
            self.call("POST", SHOP + f"/requests/{rid}/cancel", LEARNER)
            self.assertEqual(self.me()["balance"], first["balance"])
            denied = self.call("POST", SHOP + "/requests", LEARNER,
                {"request_key": str(uuid.uuid4()), "items": [{"sku": "paddlezlam-pro-set", "quantity": 1}],"shipping":TEST_SHIPPING}, status=409)
            self.assertEqual(denied["detail"]["error"], "champion_milestone_locked")

        # Pausing the source retains established shop credits, and removal
        # prevents an outstanding unreviewed task from becoming an award.
        self.assertEqual(self.me()["balance"]["shop_bonus_points"], 0)
        self.assertEqual(self.me()["balance"]["shop_bonus_pending"], 160)
        pending, _ = self.assignment(program, 5)
        self.call("POST", pending + "/publish", PRO)
        self.call("PUT", pending + "/my-response", LEARNER, {"action": "submit", "response": "fictional pending"})
        before = self.me()["balance"]["rank_points"]
        self.call("DELETE", PRACTICE + f"/programs/{program}/members/{LEARNER}", PRO)
        self.call("POST", pending + f"/responses/{LEARNER}/review", PRO, {"feedback": "must be denied"}, status=404)
        self.assertEqual(self.me()["balance"]["rank_points"], before)

if __name__ == "__main__":
    unittest.main(verbosity=2)
