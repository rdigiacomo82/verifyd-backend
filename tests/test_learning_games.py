"""Isolated ranked-game contract tests. No user accounts, services or database."""
import copy
import importlib
import json
import sys
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

from fastapi import HTTPException
from pydantic import ValidationError


class Store:
    """Emulate the mission transaction, including rollback and unique awards."""
    def __init__(self):
        self.sessions = {}
        self.awards = {}
        self.remaining = 20
        self.locked = False

    def __enter__(self):
        self.before = copy.deepcopy((self.sessions, self.awards, self.remaining))
        return self

    def __exit__(self, error, *_):
        if error:
            self.sessions, self.awards, self.remaining = self.before
        self.locked = False

    def cursor(self):
        return self

    def fetchone(self):
        return self.row

    def execute(self, query, params=()):
        sql = " ".join(query.lower().split())
        self.row = None
        if "pg_advisory_xact_lock" in sql:
            self.locked = True
        elif sql.startswith("delete from verifyd_learning_sessions"):
            assert self.locked and "identity_id=%s" in sql and "expires_at <= now()" in sql
            now = datetime.now(timezone.utc)
            self.sessions = {sid: s for sid, s in self.sessions.items()
                             if s["identity_id"] != params[0] or s["expires_at"] > now}
        elif sql.startswith("select count(*) as n from verifyd_learning_sessions"):
            assert self.locked and "interval '24 hours'" in sql
            self.row = {"n": sum(s["identity_id"] == params[0] for s in self.sessions.values())}
        elif sql.startswith("insert into verifyd_learning_sessions"):
            sid, uid, challenge, points, questions, token = params
            self.sessions[sid] = dict(identity_id=uid, challenge_id=challenge, points=points,
                questions_json=json.loads(questions), step=0, correct_count=0, step_token=token,
                expires_at=datetime.now(timezone.utc) + timedelta(days=1), completed_at=None)
        elif "from verifyd_learning_sessions" in sql and "for update" in sql:
            sid, uid = params
            row = self.sessions.get(sid)
            if row and row["identity_id"] == uid:
                self.row = row.copy()
        elif sql.startswith("update verifyd_learning_sessions"):
            step, score, token, done, clear, sid = params
            record = self.sessions[sid]
            record.update(step=step, correct_count=score, step_token=token,
                          completed_at=datetime.now(timezone.utc) if done else None)
            if clear:
                record["questions_json"] = []
        elif sql.startswith("insert into verifyd_circle_rank_awards"):
            award_id, uid, challenge, points, evidence = params
            assert "'game'" in sql and "on conflict do nothing returning award_id" in sql
            if (uid, challenge) not in self.awards:
                self.awards[uid, challenge] = points
                self.row = {"award_id": award_id}
        else:
            raise AssertionError("Unexpected SQL: " + sql[:100])


class LearningGames(unittest.TestCase):
    def setUp(self):
        self.store = Store()
        self.ranking = NS(enabled=lambda: True)
        self.schedule = MagicMock(side_effect=self.credit)
        self.enterContext(patch.dict(sys.modules, {
            "database": NS(get_db=lambda: self.store),
            "trust_voice_messages": NS(_identity_from_bearer=lambda uid:
                {"id": uid, "status": "inactive" if uid == "disabled" else "active"}),
            "trust_voice_ranks": self.ranking,
            "trust_point_credits": NS(schedule=self.schedule),
        }))
        sys.modules.pop("learning_games", None)
        self.api = importlib.import_module("learning_games")
        self.api._READY = True
        self.options = dict(area="classroom", subject="Science", topic="Biology",
                            age_band="K-2", game="match", difficulty="Standard")

    def credit(self, cur, uid, source, challenge, points):
        self.assertIs(cur, self.store)
        self.assertEqual(source, "rank")
        self.assertEqual(self.store.awards[uid, challenge], points)
        added = min(self.store.remaining, points)
        self.store.remaining -= added
        return added, points - added

    def start(self, uid="learner", **changes):
        return self.api.start(self.api.Start(**{**self.options, **changes}), uid)

    def play(self, session, score=4, uid="learner"):
        sid, token = session["session_id"], session["step_token"]
        public = session["question"]
        questions = self.store.sessions[sid]["questions_json"]
        for step, item in enumerate(questions):
            self.assertEqual(set(public), {"prompt", "step", "options", "total_steps"})
            self.assertEqual((public["step"], public["total_steps"]), (step, 4))
            self.assertEqual(len(set(public["options"])), 3)
            choice = (item["correct"] + int(step >= score)) % 3
            data = self.api.Answer(step=step, choice=choice, step_token=token)
            result = self.api.answer(sid, data, uid)
            self.assertEqual(result["correct"], step < score)
            self.assertEqual(result["explanation"], item["explanation"])
            if step < 3:
                self.assertFalse(result["rank_updated"] or result["completed"] or result["passed"])
                self.assertNotEqual(result["next_step_token"], token)
            public, token = result["next_question"], result["next_step_token"]
        self.assertIsNone(token)
        self.assertIsNone(public)
        self.assertTrue(result["completed"])
        self.assertEqual(result["correct_count"], score)
        self.assertEqual(result["passed"], score >= 3)
        self.assertEqual(self.store.sessions[sid]["questions_json"], [])
        self.http_error(409, self.api.answer, sid, data, uid)
        return result

    def http_error(self, status, action, *args, **kwargs):
        with self.assertRaises(HTTPException) as ctx:
            action(*args, **kwargs)
        self.assertEqual(ctx.exception.status_code, status)

    def test_first_verified_win_and_difficulty_awards(self):
        for difficulty, points in (("Introductory", 1), ("Standard", 2),
                                   ("Advanced", 3), ("Challenge", 5)):
            session = self.start(difficulty=difficulty)
            self.assertEqual(session["points_if_first_verified_win"], points)
            win = self.play(session, score=3)
            self.assertEqual(win["points_added"], points)
            self.assertFalse(win["already_earned"])
            self.assertTrue(win["rank_updated"])
        self.assertEqual(len(self.store.awards), 4)

    def test_failed_attempt_then_win_and_age_change_do_not_reaward(self):
        self.store.remaining = 1
        loss = self.play(self.start(), score=2)
        self.assertFalse(loss["rank_updated"])
        self.schedule.assert_not_called()
        win = self.play(self.start())
        self.assertEqual((win["points_added"], win["points_pending"]), (1, 1))
        for age in ("K-2", "3-5"):
            replay = self.play(self.start(age_band=age))
            self.assertTrue(replay["already_earned"])
            self.assertFalse(replay["rank_updated"])
            self.assertEqual((replay["points_added"], replay["points_pending"]), (0, 0))
        self.schedule.assert_called_once()
        self.assertEqual(len(self.store.awards), 1)

    def test_therapy_all_pending_and_private_ledger_key(self):
        self.store.remaining = 0
        session = self.start(area="therapy", subject="Speech & Language", topic="Fluency",
                             age_band="Adults (18+)", difficulty="Challenge")
        result = self.play(session)
        self.assertEqual((result["points_added"], result["points_pending"]), (0, 5))
        self.assertTrue(result["rank_updated"])
        self.assertNotIn("Fluency", str(self.store.awards))

    def test_step_token_owner_and_expiry(self):
        session = self.start()
        sid = session["session_id"]
        data = self.api.Answer(step=0, choice=1, step_token=session["step_token"])
        self.http_error(404, self.api.answer, sid, data, "someone-else")
        self.http_error(409, self.api.answer, sid, data.model_copy(update={"step": 1}), "learner")
        self.api.answer(sid, data, "learner")
        self.http_error(409, self.api.answer, sid, data, "learner")
        self.http_error(409, self.api.answer, sid, data.model_copy(update={"step": 1}), "learner")
        self.store.sessions[sid]["expires_at"] = datetime.now(timezone.utc) - timedelta(seconds=1)
        self.http_error(410, self.api.answer, sid, data, "learner")
        self.schedule.assert_not_called()

    def test_expired_session_cleanup_preserves_other_users_and_credit(self):
        win = self.start()
        self.play(win)
        other = self.start("other")
        active = self.start()
        for session in (win, other):
            row = self.store.sessions[session["session_id"]]
            row["expires_at"] = datetime.now(timezone.utc) - timedelta(seconds=1)
        repeat = self.start()
        self.assertNotIn(win["session_id"], self.store.sessions)
        self.assertIn(other["session_id"], self.store.sessions)
        self.assertIn(active["session_id"], self.store.sessions)
        self.assertTrue(self.play(repeat)["already_earned"])
        self.schedule.assert_called_once()

    def test_credit_failure_rolls_back_completion(self):
        session = self.start()
        self.schedule.side_effect = RuntimeError("unavailable")
        with self.assertRaises(RuntimeError):
            self.play(session)
        self.assertFalse(self.store.awards)
        sid = session["session_id"]
        row = self.store.sessions[sid]
        self.assertEqual(row["step"], 3)
        self.assertIsNone(row["completed_at"])
        self.schedule.side_effect = self.credit
        answer = self.api.Answer(step=3, choice=row["questions_json"][3]["correct"],
                                 step_token=row["step_token"])
        self.assertEqual(self.api.answer(sid, answer, "learner")["points_added"], 2)

    def test_invalid_inputs_identity_and_daily_session_limit(self):
        for params in ({"points": 5}, {"passed": True}, {"age": 7}):
            self.assertRaises(ValidationError, self.start, **params)
        for params in ({"choice": True}, {"step": "0"}, {"points": 50}, {"step_token": "é" * 22}):
            self.assertRaises(ValidationError, self.api.Answer,
                              **{**dict(step=0, choice=1, step_token="x"*42), **params})
        for key in ("subject", "topic", "game", "age_band"):
            self.http_error(422, self.start, **{key: "not in catalog"})
        for uid in ("disabled", None):
            self.http_error(401, self.start, uid)
        self.assertFalse(self.store.sessions)
        for _ in range(30):
            self.start()
        self.http_error(429, self.start)
        session = self.start("other")
        self.ranking.enabled = lambda: False
        self.http_error(404, self.start, "other")
        data = self.api.Answer(step=0, choice=0, step_token=session["step_token"])
        self.http_error(404, self.api.answer, session["session_id"], data, "other")
        self.schedule.assert_not_called()
