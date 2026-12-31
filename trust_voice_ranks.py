"""VeriFYD Circle Achievements & Trust Cards pilot v0.1.

Disabled by default (VERIFYD_CIRCLE_RANKING_ENABLED=1). Dedicated tables;
no mutation of identity or clinical session records. This is an ACHIEVEMENT
rank, not proof of identity/organization verification or safety.

Trusted game services may call award_verified_challenge() ONLY after server
validation. There is deliberately no public endpoint accepting a points total,
raw activity result, or client-supplied completion as proof.
"""
from __future__ import annotations

import trust_point_credits as credits
import nova_rewards
import nova_coins
import os
import threading
import uuid
from typing import Literal, Optional

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel

from database import get_db
from trust_voice_messages import _identity_from_bearer

router = APIRouter(prefix="/trust-voice/ranks", tags=["Circle Achievements"])
_schema_lock = threading.Lock()
_schema_ready = False

# Printed card numbering follows the user-provided 01/05 ... 05/05 artwork.
TIERS = nova_rewards.RULES

# Controlled, server-only challenge IDs. No public client-award endpoint.
# Every additional challenge must be explicitly reviewed before release.
CHALLENGES = {
    "circle-match": {"label": "Circle Match (any difficulty)", "kind": "game", "points": 100},
}
# Approved once-per-game-and-difficulty Arcade achievements. Only the
# authenticated server-side round validator may insert these awards.
for _game, _label in (
    ("pattern", "Pattern Builder"), ("logic", "Logic Sequences"),
    ("word", "Word Explorer"), ("route", "Route Finder"),
    ("mosaic", "Mosaic Match"),
    ("math-orbit", "Math Orbit"), ("eco-explorer", "Eco Explorer"),
    ("story-sleuth", "Story Sleuth"), ("map-quest", "Map Quest"),
    ("code-runner", "Code Runner"), ("budget-boss", "Budget Boss"),
):
    for _level, _points in (("beginner", 10), ("explorer", 25), ("expert", 50)):
        CHALLENGES[f"arcade-{_game}-{_level}"] = {
            "label": f"{_label} · {_level.title()}",
            "kind": "game", "points": _points,
        }

AVATAR_UNLOCKS = {
    level: ["default", *["nova", "pixel", "echo", "spark", "luna"][:level]]
    for level in range(len(TIERS))
}


def enabled():
    return os.getenv("VERIFYD_CIRCLE_RANKING_ENABLED", "0").strip().lower() in ("1", "true", "on", "yes")


def _require_enabled():
    if not enabled():
        raise HTTPException(404, detail={"error": "circle_ranks_unavailable"})


def _owner(authorization: Optional[str]):
    _require_enabled()
    identity = _identity_from_bearer(authorization)
    if identity.get("status") != "active":
        raise HTTPException(401, detail={"error": "session_required"})
    return identity


def _schema():
    global _schema_ready
    if _schema_ready:
        return
    with _schema_lock:
        if _schema_ready:
            return
        with get_db() as conn:
            cur = conn.cursor()
            cur.execute("""
                CREATE TABLE IF NOT EXISTS verifyd_circle_rank_profiles (
                    identity_id TEXT PRIMARY KEY REFERENCES verifyd_identities(id) ON DELETE CASCADE,
                    show_public_number BOOLEAN NOT NULL DEFAULT FALSE,
                    selected_avatar TEXT NOT NULL DEFAULT 'default',
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS verifyd_circle_rank_awards (
                    award_id TEXT PRIMARY KEY,
                    identity_id TEXT NOT NULL REFERENCES verifyd_identities(id) ON DELETE CASCADE,
                    challenge_id TEXT NOT NULL,
                    kind TEXT NOT NULL CHECK(kind IN ('game', 'challenge')),
                    points INTEGER NOT NULL CHECK(points BETWEEN 1 AND 1000),
                    evidence_ref TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    UNIQUE(identity_id, challenge_id),
                    UNIQUE(challenge_id, evidence_ref)
                )
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_circle_rank_awards_identity
                ON verifyd_circle_rank_awards(identity_id)
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS verifyd_circle_rank_card_requests (
                    request_id TEXT PRIMARY KEY,
                    identity_id TEXT NOT NULL REFERENCES verifyd_identities(id) ON DELETE CASCADE,
                    level INTEGER NOT NULL CHECK(level BETWEEN 1 AND 6),
                    status TEXT NOT NULL DEFAULT 'requested'
                        CHECK(status IN ('requested', 'review', 'approved', 'mailed', 'cancelled')),
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    UNIQUE(identity_id, level)
                )
            """)
            nova_rewards.migrate(cur)
            credits.migrate(cur)
        _schema_ready = True


def tier_for(points, unique, games):
    winner = TIERS[0]
    for tier in TIERS[1:]:
        if points >= tier["min_points"]:
            winner = tier
    return winner


def _snapshot(identity_id: str, owner: bool = False):
    _schema()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""SELECT show_public_number, selected_avatar
                       FROM verifyd_circle_rank_profiles WHERE identity_id=%s""", (identity_id,))
        profile = cur.fetchone() or {}
        # A consistent view of all receipts and their future daily slices.
        # Verified work cannot be replayed while its points are waiting.
        credits.lock(cur, identity_id)
        cur.execute(f"""WITH available AS (
                SELECT a.kind,a.points-COALESCE(q.held,0) AS credited
                FROM verifyd_circle_rank_awards a
                LEFT JOIN (SELECT ref,SUM(points) AS held FROM verifyd_trust_point_credits
                    WHERE identity_id=%s AND source='rank' AND credit_on>{credits.TODAY}
                    GROUP BY ref) q ON q.ref=a.challenge_id
                WHERE a.identity_id=%s)
            SELECT COALESCE(SUM(credited),0) AS points,
                EXISTS(SELECT 1 FROM verifyd_nova_legacy WHERE identity_id=%s) AS legacy_nova,
                COUNT(*) FILTER (WHERE credited>0) AS unique_count,
                COUNT(*) FILTER (WHERE credited>0 AND kind='game') AS game_count,
                COUNT(*) FILTER (WHERE credited=0) AS pending_achievements
            FROM available""", (identity_id,identity_id,identity_id))
        totals = cur.fetchone() or {}
        if owner:
            daily = credits.summary(cur, identity_id)
            cur.execute(f"""SELECT a.challenge_id,a.created_at,a.points AS earned_points,
                    a.points-COALESCE(q.held,0) AS points, COALESCE(q.held,0) AS pending_points
                FROM verifyd_circle_rank_awards a
                LEFT JOIN (SELECT ref,SUM(points) AS held FROM verifyd_trust_point_credits
                    WHERE identity_id=%s AND source='rank' AND credit_on>{credits.TODAY}
                    GROUP BY ref) q ON q.ref=a.challenge_id
                WHERE a.identity_id=%s ORDER BY a.created_at DESC,a.challenge_id LIMIT 100""",
                (identity_id, identity_id))
            awards = [dict(row) for row in cur.fetchall()]
            cur.execute("""SELECT level, status, created_at,
                           EXISTS(SELECT 1 FROM verifyd_nova_mail m WHERE m.request_id=r.request_id)
                           AS mailing_address_submitted FROM verifyd_circle_rank_card_requests r
                           WHERE identity_id=%s ORDER BY level""", (identity_id,))
            requests = [dict(row) for row in cur.fetchall()]
            owned_coins = nova_coins.owned(cur,identity_id)
        else:
            requests = []
    points = int(totals.get("points") or 0)
    unique = int(totals.get("unique_count") or 0)
    games = int(totals.get("game_count") or 0)
    tier = tier_for(points, unique, games)
    if not tier["level"] and totals.get("legacy_nova"):
        tier = TIERS[1]
    show = bool(profile.get("show_public_number", False))
    selected = profile.get("selected_avatar") or "default"
    if selected not in AVATAR_UNLOCKS[tier["level"]]:
        selected = "default"
    data = {
        "identity_id": identity_id,
        "tier": tier,
        "show_public_number": show,
        "public_number": points if show else None,
        "score_label": "Activity points — not an identity verification",
        "selected_avatar": selected,
    }
    if owner:
        data.update({
            "points": points,
            **daily,
            "pending_achievements": int(totals.get("pending_achievements") or 0),
            "unique_achievements": unique,
            "unique_games": games,
            "reward_rules": TIERS,
            "next_tier": TIERS[tier["level"] + 1] if tier["level"] + 1 < len(TIERS) else None,
            "unlocked_avatars": AVATAR_UNLOCKS[tier["level"]],
            "awards": awards,
            "card_requests": requests,
            "owned_coins": owned_coins,
            "nova_coin": nova_rewards.coin_status(points, unique, games),
            "nova_mailing_enabled": nova_rewards.cipher() is not None,
            "eligible_cards": [t["card"] for t in TIERS[1:tier["level"] + 1] if t["card"]],
        })
    return data


class RankSettings(BaseModel):
    show_public_number: Optional[bool] = None
    selected_avatar: Optional[Literal["default", "nova", "pixel", "echo", "spark", "luna"]] = None


@router.get("/catalog")
def catalog():
    _require_enabled()
    return {
        "version": "0.3.0", "tiers": TIERS,
        "daily_limit": credits.DAILY_LIMIT, "time_zone": credits.TIME_ZONE,
        "weekend_credits": False,
        "points_policy": "Up to 20 points are credited each weekday, Eastern time. Extra points and weekend earnings carry forward automatically.",
        "challenges": [{**c, "id": key, "status": "server_verified" if key.startswith("arcade-") else "verification_integration_pending"}
                       for key, c in CHALLENGES.items()],
        "warning": "Achievements are not a substitute for VeriFYD identity verification.",
    }


@router.get("/me")
def my_rank(authorization: Optional[str] = Header(default=None)):
    identity = _owner(authorization)
    return _snapshot(identity["id"], owner=True)


@router.patch("/me/settings")
def settings(payload: RankSettings, authorization: Optional[str] = Header(default=None)):
    identity = _owner(authorization)
    if payload.show_public_number is None and payload.selected_avatar is None:
        raise HTTPException(400, detail={"error": "no_changes"})
    before = _snapshot(identity["id"], owner=True)
    selected = payload.selected_avatar if payload.selected_avatar is not None else before["selected_avatar"]
    if selected not in before["unlocked_avatars"]:
        raise HTTPException(403, detail={"error": "avatar_locked"})
    show = payload.show_public_number if payload.show_public_number is not None else before["show_public_number"]
    with get_db() as conn:
        conn.cursor().execute("""
            INSERT INTO verifyd_circle_rank_profiles (identity_id, show_public_number, selected_avatar)
            VALUES (%s,%s,%s)
            ON CONFLICT (identity_id) DO UPDATE SET
                show_public_number=EXCLUDED.show_public_number,
                selected_avatar=EXCLUDED.selected_avatar,
                updated_at=NOW()
        """, (identity["id"], show, selected))
    return _snapshot(identity["id"], owner=True)


@router.get("/public/{identity_id}")
def public_rank(identity_id: str):
    _require_enabled()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("SELECT 1 FROM verifyd_identities WHERE id=%s AND status=%s", (identity_id, "active"))
        if not cur.fetchone():
            raise HTTPException(404, detail={"error": "identity_not_found"})
    return _snapshot(identity_id, owner=False)


@router.post("/me/cards/{level}/request", status_code=202)
def request_card(level: int, authorization: Optional[str] = Header(default=None)):
    identity = _owner(authorization)
    if level not in nova_rewards.CARDS:
        raise HTTPException(400, detail={"error": "invalid_level"})
    snapshot = _snapshot(identity["id"], owner=True)
    if snapshot["tier"]["level"] < level:
        raise HTTPException(403, detail={"error": "card_locked"})
    # No address input accepted here; manual review is required for fulfillment.
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO verifyd_circle_rank_card_requests(request_id, identity_id, level)
            VALUES (%s,%s,%s)
            ON CONFLICT(identity_id, level) DO NOTHING
        """, (str(uuid.uuid4()), identity["id"], level))
        cur.execute("""SELECT status FROM verifyd_circle_rank_card_requests
                       WHERE identity_id=%s AND level=%s""", (identity["id"], level))
        result = cur.fetchone() or {}
    return {"level": level, "status": result.get("status", "requested"),
            "fulfillment": "pending_manual_review", "mailing_address_submitted": False}


def award_verified_challenge(identity_id: str, challenge_id: str, evidence_ref: str):
    """ONLY call after server validation. Never expose as a raw request handler.

    DB uniqueness prevents replay of a challenge or server-issued evidence.
    """
    _require_enabled()
    definition = CHALLENGES.get(challenge_id)
    if not definition or not evidence_ref or not identity_id:
        raise ValueError("Unknown challenge or missing verified evidence")
    _schema()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO verifyd_circle_rank_awards
            (award_id, identity_id, challenge_id, kind, points, evidence_ref)
            VALUES (%s,%s,%s,%s,%s,%s)
            ON CONFLICT DO NOTHING
            RETURNING award_id
        """, (str(uuid.uuid4()), identity_id, challenge_id, definition["kind"], definition["points"], evidence_ref))
        awarded = bool(cur.fetchone())
        added, pending = credits.schedule(cur, identity_id, 'rank', challenge_id, definition['points']) if awarded else (0, 0)
    return {"awarded": awarded, "challenge_id": challenge_id,
            "points_added": added, "points_pending": pending,
            "rank": _snapshot(identity_id, owner=True)}


nova_rewards.install(router, _owner, _snapshot, get_db)

# Owner-only shared reward balances. No shipping, checkout, or redemption routes.
from verifyd_shared_wallet import router as shared_wallet_router
router.include_router(shared_wallet_router)

# Disabled full rewards checkout, alongside the existing reversible shared wallet.
from verifyd_rewards_shop import router as rewards_shop_router
router.include_router(rewards_shop_router)
