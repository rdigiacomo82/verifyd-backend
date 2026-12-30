"""Server-scored learning games. Keep answers private until each step is committed."""
import json
import secrets
import threading
import uuid
from datetime import datetime, timezone
from typing import Literal

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from database import get_db
from verifyd_learning import POINTS, game_rounds

router = APIRouter(prefix="/learning-games", tags=["Learning games"])
_READY = False
_LOCK = threading.Lock()
ROUNDS = 4
PASS = 3


class Start(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    area: Literal["classroom", "therapy"]
    subject: str = Field(min_length=1, max_length=40)
    topic: str = Field(min_length=1, max_length=50)
    age_band: str = Field(min_length=1, max_length=64)
    difficulty: Literal["Introductory", "Standard", "Advanced", "Challenge"]
    game: str = Field(min_length=1, max_length=40)


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    step: int = Field(ge=0, lt=ROUNDS)
    choice: int = Field(ge=0, le=2)
    step_token: str = Field(min_length=16, max_length=128, pattern=r"^[a-zA-Z0-9_-]+$")


def _identity(authorization):
    from trust_voice_ranks import enabled
    from trust_voice_messages import _identity_from_bearer

    if not enabled():
        raise HTTPException(404, detail={"error": "learning_games_unavailable"})
    account = _identity_from_bearer(authorization)
    if not account or account.get("status") != "active" or not account.get("id"):
        raise HTTPException(401, detail={"error": "session_required"})
    return str(account["id"])


def _schema():
    global _READY
    if _READY:
        return
    with _LOCK:
        if _READY:
            return
        from trust_voice_ranks import _schema as ensure_rank_schema

        ensure_rank_schema()
        with get_db() as conn:
            cur = conn.cursor()
            cur.execute("SELECT pg_advisory_xact_lock(hashtext('verifyd:learning-games-schema'))")
            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_learning_sessions (
                session_id TEXT PRIMARY KEY,
                identity_id TEXT NOT NULL REFERENCES verifyd_identities(id) ON DELETE CASCADE,
                challenge_id TEXT NOT NULL,
                points INTEGER NOT NULL CHECK(points BETWEEN 1 AND 5),
                questions_json JSONB NOT NULL,
                step INTEGER NOT NULL DEFAULT 0 CHECK(step BETWEEN 0 AND 4),
                correct_count INTEGER NOT NULL DEFAULT 0 CHECK(correct_count BETWEEN 0 AND step),
                step_token TEXT NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                expires_at TIMESTAMPTZ NOT NULL DEFAULT NOW() + INTERVAL '24 hours',
                completed_at TIMESTAMPTZ
            )""")
            cur.execute("""CREATE INDEX IF NOT EXISTS idx_learning_sessions_identity
                ON verifyd_learning_sessions (identity_id, created_at DESC)""")
        _READY = True


def _challenge(data):
    # Age changes examples only. Avoid putting therapy labels in rank history.
    key = json.dumps([data.area, data.subject, data.topic, data.game], separators=(",", ":"))
    return f"learning:{uuid.uuid5(uuid.NAMESPACE_URL, 'vfvid.com/learning/' + key)}:{data.difficulty.lower()}"


def _public(question, index):
    return {"step": index, "total_steps": ROUNDS, "prompt": question["prompt"],
            "options": question["choices"]}


@router.post("/start", status_code=201)
def start(payload: Start, authorization: str | None = Header(default=None)):
    user = _identity(authorization)
    try:
        questions = game_rounds(**payload.model_dump())
    except ValueError:
        raise HTTPException(422, detail={"error": "invalid_learning_options"}) from None
    if len(questions) != ROUNDS or any(
        len(q["choices"]) != 3 or len(set(q["choices"])) != 3
        or type(q["correct"]) is not int or not 0 <= q["correct"] <= 2
        for q in questions
    ):
        raise HTTPException(503, detail={"error": "learning_rounds_unavailable"})

    _schema()
    points = POINTS[payload.difficulty]
    session_id = str(uuid.uuid4())
    token = secrets.token_urlsafe(32)
    with get_db() as conn:
        cur = conn.cursor()
        # Serialize only this user's starts to keep simultaneous taps within quota.
        cur.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s,0))", ("learning-start:" + user,))
        # Receipts live in the separate rank ledger, so deleting expired sessions
        # cannot reset a win. Never touch another user's history or active play.
        cur.execute("""DELETE FROM verifyd_learning_sessions
            WHERE identity_id=%s AND expires_at <= NOW()
              AND created_at <= NOW()-INTERVAL '24 hours'""", (user,))
        cur.execute("""SELECT COUNT(*) AS n FROM verifyd_learning_sessions
            WHERE identity_id=%s AND created_at > NOW()-INTERVAL '24 hours'""", (user,))
        if int(cur.fetchone()["n"]) >= 30:
            raise HTTPException(429, detail={"error": "too_many_learning_sessions"})
        cur.execute("""INSERT INTO verifyd_learning_sessions
            (session_id,identity_id,challenge_id,points,questions_json,step_token)
            VALUES (%s,%s,%s,%s,%s::jsonb,%s)""",
            (session_id, user, _challenge(payload), points, json.dumps(questions), token))
    return {"session_id": session_id, "step_token": token, "question": _public(questions[0], 0),
            "ranked": True, "points_if_first_verified_win": points, "required_points": 0,
            "pass_threshold": PASS}


@router.post("/{session_id}/answer")
def answer(session_id: str, payload: Answer, authorization: str | None = Header(default=None)):
    import trust_point_credits as credits

    user = _identity(authorization)
    _schema()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""SELECT challenge_id,points,questions_json,step,correct_count,step_token,
                       expires_at,completed_at FROM verifyd_learning_sessions
                       WHERE session_id=%s AND identity_id=%s FOR UPDATE""", (session_id, user))
        row = cur.fetchone()
        if not row:
            raise HTTPException(404, detail={"error": "learning_session_unavailable"})
        if row["completed_at"] is not None:
            raise HTTPException(409, detail={"error": "learning_already_completed"})
        if row["expires_at"] <= datetime.now(timezone.utc):
            raise HTTPException(410, detail={"error": "learning_session_expired"})
        index = int(row["step"])
        if index != payload.step or not secrets.compare_digest(row["step_token"], payload.step_token):
            raise HTTPException(409, detail={"error": "learning_step_mismatch"})
        questions = row["questions_json"]
        if isinstance(questions, str):
            questions = json.loads(questions)
        if len(questions) != ROUNDS:
            raise HTTPException(409, detail={"error": "learning_question_mismatch"})
        current = questions[index]
        correct = payload.choice == current["correct"]
        score = int(row["correct_count"]) + int(correct)
        done = index + 1 == ROUNDS
        passed = done and score >= PASS
        next_token = secrets.token_urlsafe(32)
        # Discard the question set after completion. Retain the row for replay
        # rejection and the 24-hour quota, without storing submitted answers.
        cur.execute("""UPDATE verifyd_learning_sessions SET
                step=%s,correct_count=%s,step_token=%s,
                completed_at=CASE WHEN %s THEN NOW() ELSE NULL END,
                questions_json=CASE WHEN %s THEN '[]'::jsonb ELSE questions_json END
                WHERE session_id=%s""", (index + 1, score, next_token, done, done, session_id))
        added = pending = 0
        duplicate = False
        if passed:
            challenge = row["challenge_id"]
            points = int(row["points"])
            cur.execute("""INSERT INTO verifyd_circle_rank_awards
                (award_id,identity_id,challenge_id,kind,points,evidence_ref)
                VALUES (%s,%s,%s,'game',%s,%s)
                ON CONFLICT DO NOTHING RETURNING award_id""",
                (str(uuid.uuid4()), user, challenge, points, f"learning-session:{session_id}"))
            duplicate = cur.fetchone() is None
            if not duplicate:
                added, pending = credits.schedule(cur, user, "rank", challenge, points)
    return {"correct": correct, "explanation": current["explanation"],
            "completed": done, "passed": passed, "correct_count": score, "total_steps": ROUNDS,
            "next_step_token": None if done else next_token,
            "next_question": None if done else _public(questions[index + 1], index + 1),
            "points_added": added, "points_pending": pending, "already_earned": duplicate,
            "rank_updated": bool(added or pending)}
