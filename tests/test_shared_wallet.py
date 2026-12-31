"""Owner-only API integration with a disposable local PostgreSQL cluster.

Run in a separate process with SHOP_TEST_PORT and PGPASSWORD supplied by the
isolated test runner. All HTTP calls stay inside FastAPI's TestClient.
"""

import contextlib
import os
import sys
import types
import unittest
import uuid
from pathlib import Path

if __name__ != "__main__":
    raise unittest.SkipTest("Run as a standalone disposable PostgreSQL test")

import psycopg2
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from psycopg2.extras import RealDictCursor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for name in list(os.environ):
    if name.startswith("PG") and name != "PGPASSWORD":
        os.environ.pop(name)

SCHEMA = "wallet_test_" + uuid.uuid4().hex
BASE = "/trust-voice/ranks/shop/wallet"
PEOPLE = ("a", "b", "verifyd", "appreview", "slpdemo", "principal", "inactive", "unverified")


def connect():
    return psycopg2.connect(
        host="127.0.0.1",
        hostaddr="127.0.0.1",
        dbname="postgres",
        user=os.environ.get("SHOP_TEST_USER", "postgres"),
        port=int(os.environ["SHOP_TEST_PORT"]),
        connect_timeout=3,
        cursor_factory=RealDictCursor,
    )


@contextlib.contextmanager
def db():
    with contextlib.closing(connect()) as conn, conn:
        conn.cursor().execute("SET LOCAL search_path TO " + SCHEMA)
        yield conn


def identity(uid):
    with db() as conn:
        cur = conn.cursor()
        cur.execute("SELECT * FROM verifyd_identities WHERE id=%s AND status='active'", (uid,))
        return cur.fetchone()


def token(value):
    # Simulate the production verifier rejecting an invalid/revoked session.
    if value not in PEOPLE + ("legacy", "review", "simulation", "demo"):
        raise HTTPException(401)
    payload = {
        "purpose": "trust_voice_session",
        "session_id": "session-" + value,
        "identity_id": value if value in PEOPLE else "a",
    }
    if value == "legacy":
        payload.pop("session_id")
    if value == "review":
        payload["purpose"] = "safety_apple_review_v1"
    if value == "simulation":
        payload["simulation_only"] = True
    if value == "demo":
        payload["demo"] = True
    return payload


def stub(name, **attrs):
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    sys.modules[name] = module


stub("database", get_db=db)
stub("trust_voice_ranks", enabled=lambda: True, _schema=lambda: None)
stub("trust_voice_signaling", _identity_by_id=identity, _verify_token=token)
import trust_point_credits as credits
import verifyd_shared_wallet as wallet

app = FastAPI()
app.include_router(wallet.router, prefix="/trust-voice/ranks")


def call(user="a", method="GET", path=BASE, **kwargs):
    headers = {"Authorization": "Bearer " + user} if user else {}
    with TestClient(app) as client:
        return client.request(method, path, headers=headers, **kwargs)


def award(cur, user, challenge, evidence, amount, kind="challenge"):
    cur.execute(
        """INSERT INTO verifyd_circle_rank_awards
                   (identity_id, challenge_id, evidence_ref, points, kind)
                   VALUES (%s,%s,%s,%s,%s)""",
        (user, challenge, evidence, amount, kind),
    )


def classroom(cur, user, amount=5):
    task = str(uuid.uuid4())
    award(cur, user, "classroom:" + task, f"classroom-review:{task}:{user}", amount)


class WalletTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with contextlib.closing(connect()) as conn, conn:
            cur = conn.cursor()
            cur.execute("CREATE SCHEMA " + SCHEMA)
            cur.execute("SET LOCAL search_path TO " + SCHEMA)
            cur.execute("""
                CREATE TABLE verifyd_identities(
                    id TEXT PRIMARY KEY, status TEXT, email_verified BOOLEAN,
                    handle TEXT, handle_lower TEXT, email_lower TEXT);
                CREATE TABLE vf_org_requests(
                    name TEXT, email TEXT, state TEXT, identity_id TEXT);
                CREATE TABLE verifyd_circle_rank_awards(
                    identity_id TEXT REFERENCES verifyd_identities(id) ON DELETE CASCADE,
                    points INTEGER, challenge_id TEXT, kind TEXT, evidence_ref TEXT,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    UNIQUE(identity_id,challenge_id), UNIQUE(challenge_id,evidence_ref));
            """)
            credits.migrate(cur)
        cls.addClassCleanup(cls.drop_test_schema)

    @staticmethod
    def drop_test_schema():
        with contextlib.closing(connect()) as conn, conn:
            conn.cursor().execute("DROP SCHEMA " + SCHEMA + " CASCADE")

    def setUp(self):
        os.environ["VERIFYD_WALLET_REQUESTS"] = "0"
        with db() as conn:
            cur = conn.cursor()
            cur.execute("TRUNCATE verifyd_identities, vf_org_requests CASCADE")
            for user in PEOPLE:
                name = "VeriFYD" if user == "verifyd" else user
                cur.execute(
                    "INSERT INTO verifyd_identities VALUES (%s,%s,%s,%s,%s,%s)",
                    (
                        user,
                        "inactive" if user == "inactive" else "active",
                        user != "unverified",
                        name,
                        name.lower(),
                        user + "@example.invalid",
                    ),
                )
            cur.execute("""INSERT INTO vf_org_requests
                           VALUES ('verifyd','verifyd@example.invalid','active','verifyd')""")

    def read(self, user="a", **kwargs):
        result = call(user, **kwargs)
        self.assertEqual(result.status_code, 200, result.text)
        self.assertIn("no-store", result.headers.get("cache-control", ""))
        body = result.json()
        self.assertEqual(body["identity_id"], user)
        self.assertIs(body["ordering_enabled"], False)
        self.assertIs(body["redemptions_enabled"], False)
        self.assertNotIn("evidence_ref", result.text)
        self.assertNotIn("@example.invalid", result.text)
        return body

    def check(self, available, pending=0, user="a"):
        balance = self.read(user)["balance"]
        self.assertEqual(balance["points_available"], available)
        self.assertEqual(balance["points_earned"], available)
        self.assertEqual(balance["pending_points"], pending)
        self.assertEqual(balance["points_reserved"], 0)
        self.assertEqual(balance["points_spent"], 0)

    def test_no_awards(self):
        self.check(0)

    def test_hold_states_and_owner_isolation(self):
        # First read initializes wallet tables. Insert hold fixtures directly so
        # this balance test never exercises real review or order submission.
        self.check(0)
        with db() as conn:
            cur = conn.cursor()
            for _ in range(160):
                classroom(cur, "a")
            for owner, state in (
                ("a", "guardian"),
                ("a", "requested"),
                ("a", "reviewed"),
                ("a", "declined"),
                ("a", "cancelled"),
                ("b", "requested"),
            ):
                cur.execute(
                    """INSERT INTO vf_wallet_holds(id, owner_id, nonce, item_id, points, state)
                               VALUES (%s,%s,%s,'mini-colored-pencils',200,%s)""",
                    (str(uuid.uuid4()), owner, str(uuid.uuid4()), state),
                )
        balance = self.read()["balance"]
        self.assertEqual(balance["points_earned"], 800)
        self.assertEqual(balance["points_reserved"], 600)
        self.assertEqual(balance["points_available"], 200)
        self.assertEqual(balance["points_spent"], 0)
        self.assertEqual(self.read("b")["balance"]["points_available"], 0)
        with db() as conn:
            conn.cursor().execute("UPDATE vf_wallet_holds SET state='cancelled' WHERE owner_id='a'")
        self.check(800)

    def test_prior_ledger_reservations_spending_and_partial_bonus(self):
        # Model a previous installation. Keep these optional tables local to
        # this one test so all other tests cover a clean installation.
        self.check(0)
        with db() as conn:
            cur = conn.cursor()
            cur.execute("""
                CREATE TABLE verifyd_shop_requests(
                    identity_id TEXT, points INTEGER, status TEXT, items JSONB);
                CREATE TABLE verifyd_shop_champion_weeks(
                    identity_id TEXT, week_start DATE, points INTEGER);
                INSERT INTO verifyd_shop_requests VALUES
                    ('a',200,'requested','[]'),('a',200,'approved','[]'),
                    ('a',300,'fulfilled','[]'),('a',200,'cancelled','[]'),
                    ('a',200,'declined','[]'),('b',300,'fulfilled','[]');
                INSERT INTO verifyd_shop_champion_weeks
                    VALUES ('a',DATE '2024-01-01',160);
            """)
            for _ in range(160):
                classroom(cur, "a")
            # One Monday installment has matured and the next seven are pending.
            # Compute the dates in New York so the assertion also holds weekends.
            cur.execute("""INSERT INTO verifyd_trust_point_credits
                           SELECT 'a','champion','2024-01-01',
                               date_trunc('week',NOW() AT TIME ZONE 'America/New_York')::date + n*7,
                               20 FROM generate_series(0,7) n""")
            posted, waiting = 20, 140
        self.addCleanup(self.remove_prior_ledger)
        balance = self.read()["balance"]
        self.assertEqual(balance["points_earned"], 800 + posted)
        self.assertEqual(balance["points_reserved"], 400)
        self.assertEqual(balance["points_spent"], 300)
        self.assertEqual(balance["points_available"], 100 + posted)
        self.assertEqual(balance["pending_points"], waiting)
        self.assertEqual(self.read()["balance"], balance)

    @staticmethod
    def remove_prior_ledger():
        with db() as conn:
            conn.cursor().execute("DROP TABLE verifyd_shop_requests, verifyd_shop_champion_weeks")

    def test_verified_producers_and_stable_repeated_reads(self):
        task = str(uuid.uuid4())
        with db() as conn:
            cur = conn.cursor()
            classroom(cur, "a", 4)
            award(cur, "a", "therapy:practice:" + task, f"practice-review:{task}:a", 5)
            award(cur, "a", "homework:k2-math-add", "verified-homework:a:k2-math-add", 60)
            award(
                cur, "a", "arcade-logic-beginner", "arcade-session:" + str(uuid.uuid4()), 10, "game"
            )
            award(
                cur,
                "a",
                "mission:design-lab:explorer",
                "ranked-mission-session:" + str(uuid.uuid4()),
                25,
                "game",
            )
        self.check(104)
        self.check(104)
        self.check(0, user="b")
        self.assertNotIn(task, str(self.read()))
        with db() as conn:
            classroom(conn.cursor(), "a", 3)
        self.check(107)

    def test_excludes_unverified_evidence_and_self_reports(self):
        task = str(uuid.uuid4())
        with db() as conn:
            cur = conn.cursor()
            award(cur, "a", "classroom:" + task, f"classroom-review:{task}:b", 5)
            award(cur, "a", "therapy:practice:" + task, f"practice-review:{task}:b", 5)
            award(cur, "a", "therapy:studio:sample", f"therapy-session:{task}:sample", 50)
            award(cur, "a", "homework:k2-math-add", "verified-homework:b:k2-math-add", 60)
            award(cur, "a", "homework:unrecognized", "verified-homework:a:unrecognized", 60)
            award(cur, "a", "arcade-logic-expert", "arcade-session:" + task, 10, "game")
            award(cur, "a", "mission:design-lab:expert", "unverified", 50, "game")
            award(cur, "a", "circle-match", task, 100, "game")
            classroom(cur, "a", 6)
        self.check(0)

    def test_reused_game_receipt_can_credit_only_once(self):
        evidence = "arcade-session:" + str(uuid.uuid4())
        with db() as conn:
            cur = conn.cursor()
            award(cur, "a", "arcade-logic-beginner", evidence, 10, "game")
            award(cur, "a", "arcade-route-beginner", evidence, 10, "game")
            award(cur, "b", "arcade-pattern-beginner", evidence, 10, "game")
        self.check(10)
        self.check(0, user="b")

    def test_excludes_future_credits_until_their_business_day(self):
        key = "homework:k2-math-add"
        with db() as conn:
            cur = conn.cursor()
            award(cur, "a", key, "verified-homework:a:k2-math-add", 60)
            posted, waiting = credits.schedule(cur, "a", "rank", key, 60)
            self.assertGreater(waiting, 0)
            # Ineligible items consume schedule capacity without funding the wallet.
            award(cur, "a", "therapy:studio:x", "studio:x:a", 50)
            credits.schedule(cur, "a", "rank", "therapy:studio:x", 50)
        self.check(posted, waiting)
        with db() as conn:
            cur = conn.cursor()
            cur.execute(
                """UPDATE verifyd_trust_point_credits SET credit_on=credit_on-28
                           WHERE identity_id='a' AND source='rank' AND ref=%s""",
                (key,),
            )
        self.check(60)

    def test_owner_only_no_stale_totals_after_account_changes(self):
        with db() as conn:
            classroom(conn.cursor(), "b", 3)
        self.check(3, user="b")
        self.check(0, user="a")
        attempt = call("a", params={"identity_id": "b"})
        if attempt.status_code == 200:
            self.assertEqual(attempt.json()["identity_id"], "a")
            self.assertEqual(attempt.json()["balance"]["points_available"], 0)
        else:
            self.assertIn(attempt.status_code, (400, 403, 422))
        with db() as conn:
            conn.cursor().execute("UPDATE verifyd_identities SET status='inactive' WHERE id='b'")
        self.assertIn(call("b").status_code, (401, 403))

    def test_denies_invalid_legacy_review_and_demo_accounts(self):
        for user in (
            None,
            "revoked",
            "legacy",
            "review",
            "simulation",
            "demo",
            "inactive",
            "unverified",
            "appreview",
            "slpdemo",
            "principal",
        ):
            with self.subTest(user=user):
                response = call(user)
                self.assertIn(response.status_code, (401, 403))
                self.assertNotIn("balance", response.text)

    def act(self, user, action, expected=200, **kwargs):
        answer = call(user, "POST", BASE + "/action", json=dict(action=action, **kwargs))
        self.assertEqual(answer.status_code, expected, (user, action, answer.text))
        if expected == 200:
            self.assertEqual(answer.json(), {"ok": True, "identity_id": user})

    def access(self, user="a", guardian=None):
        self.act(user, "enroll")
        mid = self.read(user)["membership"]["id"]
        self.assertIn(mid, str(self.read("verifyd")["operator"]))
        if guardian:
            self.act("verifyd", "link", id=mid, guardian_handle=guardian, verified=True)
        else:
            self.act("verifyd", "adult", id=mid, verified=True)
        return mid

    def seed(self, user="a", points=500):
        with db() as conn:
            cur = conn.cursor()
            cur.execute(
                """INSERT INTO verifyd_circle_rank_awards
                (identity_id,challenge_id,evidence_ref,points,kind)
                SELECT %s,'classroom:sample-'||n,'classroom-review:sample-'||n||':'||%s,5,'challenge'
                FROM generate_series(1,%s) n""",
                (user, user, points // 5),
            )

    def hold(self, user="a", item="mini-colored-pencils", expected=200):
        args = {"item_id": item, "request_key": str(uuid.uuid4())}
        self.act(user, "reserve", expected, **args)
        return args

    def test_adult_request_review_replay_release(self):
        os.environ["VERIFYD_WALLET_REQUESTS"] = "1"
        self.seed()
        self.hold(expected=403)
        self.access()
        payload = self.hold()
        self.act("a", "reserve", **payload)
        self.act(
            "a", "reserve", 409, item_id="a5-pocket-journal", request_key=payload["request_key"]
        )
        self.hold(expected=409)
        own = self.read()
        self.assertEqual(own["balance"]["points_available"], 300)
        self.assertEqual(own["balance"]["points_reserved"], 200)
        self.assertEqual(len(own["requests"]), 1)
        rid = own["requests"][0]["id"]
        self.assertIn(rid, str(self.read("verifyd")["operator"]))
        self.assertNotIn(rid, str(self.read("b")))
        self.act("b", "cancel", 409, id=rid)
        self.act("a", "review", 403, id=rid)
        self.act("verifyd", "review", id=rid)
        self.assertEqual(self.read()["requests"][0]["state"], "reviewed")
        self.assertEqual(self.read()["balance"]["points_available"], 300)
        self.act("a", "cancel", id=rid)
        self.act("a", "reserve", **payload)
        self.check(500)
        self.act("verifyd", "review", 409, id=rid)

    def test_student_consent_review_and_revocation(self):
        os.environ["VERIFYD_WALLET_REQUESTS"] = "1"
        self.seed()
        mid = self.access(guardian="@b")
        self.assertEqual(self.read("b")["guardian"]["members"][0]["state"], "invited")
        self.hold(expected=403)
        self.act("a", "consent", 403, id=mid)
        self.act("b", "consent", id=mid)
        self.hold()
        rid = self.read()["requests"][0]["id"]
        self.assertEqual(self.read()["balance"]["points_reserved"], 200)
        self.assertNotIn(rid, str(self.read("verifyd")["operator"]))
        self.assertNotIn("balance", str(self.read("b")["guardian"]))
        self.act("verifyd", "review", 409, id=rid)
        self.act("a", "approve", 409, id=rid)
        self.act("b", "approve", id=rid)
        self.assertIn(rid, str(self.read("verifyd")["operator"]))
        self.act("verifyd", "review", id=rid)
        self.hold(item="a5-pocket-journal")
        self.assertEqual(self.read()["balance"]["points_reserved"], 500)
        self.act("b", "revoke", id=mid)
        self.check(500)
        self.assertFalse(self.read("b")["guardian"]["requests"])
        self.hold(expected=403)
        self.act("b", "consent", 404, id=mid)

    def test_concurrent_holds_and_overspend(self):
        from concurrent.futures import ThreadPoolExecutor

        os.environ["VERIFYD_WALLET_REQUESTS"] = "1"
        self.seed(points=300)
        self.access()

        def post(item):
            return call(
                "a",
                "POST",
                BASE + "/action",
                json={"action": "reserve", "item_id": item, "request_key": str(uuid.uuid4())},
            ).status_code

        with ThreadPoolExecutor(2) as pool:
            self.assertEqual(
                sorted(pool.map(post, ["mini-colored-pencils", "a5-pocket-journal"])), [200, 409]
            )
        self.assertEqual(len(self.read()["requests"]), 1)
        self.assertIn(self.read()["balance"]["points_available"], (0, 100))

    def test_no_forged_operator_or_credit_mutations(self):
        os.environ["VERIFYD_WALLET_REQUESTS"] = "1"
        self.seed(points=10000)
        self.act("a", "enroll")
        mid = self.read()["membership"]["id"]
        self.act("verifyd", "adult", 422, id=mid)
        self.act("verifyd", "link", 422, verified=True, guardian_handle="a", id=mid)
        self.act("b", "adult", 403, verified=True, id=mid)
        self.act("verifyd", "adult", id=mid, verified=True)
        self.hold(item="spikeball-standard-kit", expected=409)
        self.hold(item="nonexistent", expected=422)
        self.act(
            "a",
            "reserve",
            422,
            item_id="a5-pocket-journal",
            request_key=str(uuid.uuid4()),
            points=1,
        )
        self.act(
            "a",
            "reserve",
            422,
            item_id="a5-pocket-journal",
            request_key=str(uuid.uuid4()),
            shipping={},
        )
        self.act("verifyd", "redeem", 422)
        self.hold()
        rid = self.read()["requests"][0]["id"]
        with db() as conn:
            conn.cursor().execute("UPDATE vf_org_requests SET state='revoked'")
        self.assertIsNone(self.read("verifyd")["operator"])
        self.act("verifyd", "review", 403, id=rid)
        os.environ["VERIFYD_WALLET_REQUESTS"] = "0"
        self.hold(expected=403)
        self.act("a", "cancel", id=rid)
        self.check(10000)

    def test_decline_releases_and_limits(self):
        os.environ["VERIFYD_WALLET_REQUESTS"] = "1"
        self.seed()
        self.access()
        for _ in range(3):
            self.hold()
            self.act("verifyd", "reject", id=self.read()["requests"][0]["id"])
            self.check(500)
        self.hold(expected=429)

    def test_prior_enrollment_cannot_be_bypassed(self):
        os.environ["VERIFYD_WALLET_REQUESTS"] = "1"
        self.seed()
        self.act("a", "enroll")
        mid = self.read()["membership"]["id"]
        with db() as conn:
            cur = conn.cursor()
            cur.execute(
                "CREATE TABLE verifyd_shop_k12_enrollment(identity_id TEXT, guardian_id TEXT, consented_at TIMESTAMPTZ, revoked_at TIMESTAMPTZ)"
            )
            cur.execute(
                "INSERT INTO verifyd_shop_k12_enrollment VALUES ('a','b', NOW()-INTERVAL '1 day', NULL)"
            )
        try:
            self.act("verifyd", "adult", 403, id=mid, verified=True)
            self.act("verifyd", "link", id=mid, guardian_handle="b", verified=True)
            self.act("b", "consent", id=mid)
            self.hold()
            rid = self.read()["requests"][0]["id"]
            with db() as conn:
                conn.cursor().execute("UPDATE verifyd_shop_k12_enrollment SET revoked_at=now()")
            self.act("b", "approve", 403, id=rid)
            self.act("a", "cancel", id=rid)
        finally:
            with db() as conn:
                conn.cursor().execute("DROP TABLE verifyd_shop_k12_enrollment")


if __name__ == "__main__":
    unittest.main(verbosity=2)
