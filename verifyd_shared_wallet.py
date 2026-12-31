"""Shared owner-only reward wallet. Reservations are reversible, never a sale."""

import os
import re
import threading
import uuid
from typing import Literal

from database import get_db
from fastapi import APIRouter, Header, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field

import trust_point_credits as credits

router = APIRouter(prefix="/shop", tags=["Shared rewards wallet"])
_LOCK = threading.Lock()
_READY = False
RESTRICTED = {"principal", "appreview", "slpdemo"}
RESTRICTED_EMAILS = {h + "@vfvid.com" for h in RESTRICTED}
ACTIVE = ("guardian", "requested", "reviewed")
PRICES = {
    "a5-pocket-journal": 300,
    "mini-colored-pencils": 200,
    "animal-sliding-puzzle": 250,
    "spiral-sketchbook": 500,
    "drawing-activity-kit": 800,
    "cotton-jump-rope": 400,
    "throw-and-catch-game": 500,
    "agility-cones-10": 400,
    "badminton-rackets-pair": 800,
    "soft-training-volleyball": 700,
    "flying-disc-175g": 1000,
    "soccer-ball-4-5": 1400,
    "beanbag-target-toss": 1100,
    "wooden-pickleball-kit": 1700,
    "generic-roundnet-game-kit": 2400,
    "basketball-select-size": 2500,
    "wooden-tic-tac-toe": 250,
    "wooden-hexagon-shape-puzzle": 700,
    "wooden-four-in-a-row": 1700,
    "beginner-table-tennis-racket": 1100,
    "folding-chess-checkers-board": 1100,
    "paddlezlam-rookie-21": 3000,
    "ultimate-paddlezlam-pro-series-set": 10000,
    "spikeball-standard-kit": 10000,
}
CHAMPIONS = ("ultimate-paddlezlam-pro-series-set", "spikeball-standard-kit")
ARCADE_GAMES = frozenset(
    (
        "pattern",
        "logic",
        "word",
        "route",
        "mosaic",
        "math-orbit",
        "eco-explorer",
        "story-sleuth",
        "map-quest",
        "code-runner",
        "budget-boss",
    )
)
MISSION_GAMES = frozenset(("mars-rescue", "media-detective", "debate-duel", "design-lab"))
GAME_LEVEL_POINTS = {"beginner": 10, "explorer": 25, "expert": 50}
# Current reviewed homework catalog; future assignments require server review.
HOMEWORK_IDS = frozenset(
    (
        "k2-math-add",
        "k2-ela-story",
        "k2-science-plants",
        "k2-social-community",
        "g35-math-fractions",
        "g35-ela-main-idea",
        "g35-science-erosion",
        "g35-social-maps",
        "g68-math-ratios",
        "g68-ela-claims",
        "g68-science-ecosystem",
        "g68-social-sources",
        "g912-math-linear",
        "g912-ela-rhetoric",
        "g912-science-carbon",
        "g912-social-civics",
    )
)
UUID_PATTERN = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"


def week_qualification(assignments, games, advanced_games):
    qualified = assignments >= 3 or (assignments >= 2 and games >= 1)
    stretch = qualified and (assignments >= 4 or (assignments >= 2 and advanced_games >= 1))
    return qualified, stretch


# Select once per stable server challenge AND once per completion receipt.
# Require an identity-bound review receipt for assignments; restrict physical
# rewards to reviewed practice and verified educational/game producers.
# This does not rewrite existing lifelong rank. Self-reported Studio actions
# are deliberately excluded from cash-equivalent physical reward eligibility.
def verified_awards(cur, user, enrollment):
    earliest = enrollment["consented_at"] if enrollment else None
    cur.execute(
        """SELECT a.challenge_id,a.kind,a.points,a.evidence_ref,a.created_at,
        date_trunc('week',created_at AT TIME ZONE 'America/New_York')::date AS week_start,
        (created_at < (date_trunc('week',NOW() AT TIME ZONE 'America/New_York') AT TIME ZONE 'America/New_York')) AS finished_week
        FROM verifyd_circle_rank_awards a
        WHERE a.identity_id=%s AND a.points BETWEEN 1 AND 1000
          AND a.challenge_id IS NOT NULL AND a.evidence_ref IS NOT NULL
          AND (a.kind<>'game' OR NOT EXISTS(
            SELECT 1 FROM verifyd_circle_rank_awards b WHERE b.kind='game'
            AND b.evidence_ref=a.evidence_ref AND b.identity_id<>a.identity_id
            AND (b.created_at,b.identity_id,b.challenge_id)<(a.created_at,a.identity_id,a.challenge_id)))
          AND (%s::timestamptz IS NULL OR created_at >= %s::timestamptz)
        ORDER BY created_at,challenge_id,evidence_ref,points""",
        (user, earliest, earliest),
    )
    seen_challenges = set()
    seen_evidence = set()
    eligible = []
    for r in cur.fetchall():
        challenge, evidence, kind, points = (
            r["challenge_id"],
            r["evidence_ref"],
            r["kind"],
            r["points"],
        )
        approved = False
        if kind == "challenge":
            if challenge.startswith("classroom:"):
                approved = (
                    1 <= points <= 5
                    and evidence
                    == "classroom-review:" + challenge.removeprefix("classroom:") + ":" + user
                )
            elif challenge.startswith("homework:"):
                approved = (
                    points == 60
                    and challenge.removeprefix("homework:") in HOMEWORK_IDS
                    and evidence
                    == "verified-homework:" + user + ":" + challenge.removeprefix("homework:")
                )
            elif not enrollment and challenge.startswith("therapy:practice:") and 1 <= points <= 5:
                task = challenge.removeprefix("therapy:practice:")
                approved = bool(
                    re.fullmatch(
                        r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", task
                    )
                    and evidence == "practice-review:" + task + ":" + user
                )
        elif kind == "game":
            if challenge.startswith("arcade-"):
                game, _, level = challenge.removeprefix("arcade-").rpartition("-")
                approved = bool(
                    game in ARCADE_GAMES
                    and GAME_LEVEL_POINTS.get(level) == points
                    and re.fullmatch("arcade-session:" + UUID_PATTERN, evidence)
                )
            elif challenge.startswith("mission:"):
                game, _, level = challenge.removeprefix("mission:").rpartition(":")
                approved = bool(
                    game in MISSION_GAMES
                    and GAME_LEVEL_POINTS.get(level) == points
                    and re.fullmatch("ranked-mission-session:" + UUID_PATTERN, evidence)
                )
                # Actual producer uses canonical level names; malformed or
                # unreviewed source/difficulty entries do not earn shop points.
        if not approved or challenge in seen_challenges or evidence in seen_evidence:
            continue
        seen_challenges.add(challenge)
        seen_evidence.add(evidence)
        eligible.append(r)
    return eligible


def _reject(code, reason):
    raise HTTPException(
        code, detail={"error": reason}, headers={"Cache-Control": "private, no-store"}
    )


def _auth(authorization):
    from trust_voice_signaling import _verify_token

    from trust_voice_ranks import enabled

    if not enabled() or os.getenv("VERIFYD_WALLET_DISABLED") == "1":
        _reject(404, "wallet_offline")
    if not authorization or not authorization.lower().startswith("bearer "):
        _reject(401, "session_required")
    claims = _verify_token(authorization[7:].strip())
    if (
        not claims
        or claims.get("purpose") != "trust_voice_session"
        or not claims.get("session_id")
        or not claims.get("identity_id")
        or any(claims.get(k) for k in ("simulation_only", "demo", "app_review"))
    ):
        _reject(403, "verified_session_required")
    return str(claims["identity_id"])


def _valid(row):
    return (
        row
        and row["status"] == "active"
        and row["email_verified"] is True
        and str(row["handle_lower"] or "").strip().lower().lstrip("@") not in RESTRICTED
        and str(row["email_lower"] or "").strip().lower() not in RESTRICTED_EMAILS
    )


def _identity(cur, user):
    cur.execute(
        """SELECT id, handle, handle_lower, email_lower, status, email_verified
                   FROM verifyd_identities WHERE id=%s""",
        (user,),
    )
    row = cur.fetchone()
    if not _valid(row):
        _reject(403, "verified_account_required")
    return row


def _is_operator(cur, row):
    if row["handle_lower"] != "verifyd" or str(row["handle"]).lower() != "verifyd":
        return False
    cur.execute("SELECT to_regclass('vf_org_requests') AS org")
    if not cur.fetchone()["org"]:
        return False
    cur.execute(
        """SELECT 1 FROM vf_org_requests WHERE identity_id=%s
                   AND name='verifyd' AND state='active' AND email=%s""",
        (row["id"], row["email_lower"]),
    )
    return bool(cur.fetchone())


def _schema():
    global _READY
    if _READY:
        return
    with _LOCK:
        if _READY:
            return
        from trust_voice_ranks import _schema as rank_schema

        rank_schema()
        with get_db() as conn:
            cur = conn.cursor()
            cur.execute("SELECT pg_advisory_xact_lock(hashtext('vf_wallet_v1'))")
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_shop_rank_evidence
                    ON verifyd_circle_rank_awards(evidence_ref) WHERE kind='game';
                CREATE TABLE IF NOT EXISTS vf_wallet_members (
                    id TEXT PRIMARY KEY,
                    owner_id TEXT UNIQUE NOT NULL REFERENCES verifyd_identities(id) ON DELETE CASCADE,
                    guardian_id TEXT REFERENCES verifyd_identities(id) ON DELETE SET NULL,
                    state TEXT NOT NULL CHECK(state IN ('pending','adult','invited','student','closed')),
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    CHECK(guardian_id IS NULL OR guardian_id<>owner_id)
                );
                CREATE INDEX IF NOT EXISTS vf_wallet_guardian ON vf_wallet_members(guardian_id);
                CREATE TABLE IF NOT EXISTS vf_wallet_holds (
                    id TEXT PRIMARY KEY,
                    owner_id TEXT NOT NULL REFERENCES verifyd_identities(id) ON DELETE CASCADE,
                    nonce TEXT NOT NULL, item_id TEXT NOT NULL,
                    points INTEGER NOT NULL CHECK(points>0),
                    state TEXT NOT NULL CHECK(state IN
                        ('guardian','requested','reviewed','declined','cancelled')),
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    UNIQUE(owner_id,nonce)
                );
                CREATE INDEX IF NOT EXISTS vf_wallet_owner ON vf_wallet_holds(owner_id,created_at DESC);
                CREATE INDEX IF NOT EXISTS vf_wallet_queue ON vf_wallet_holds(state,created_at);
                CREATE TABLE IF NOT EXISTS vf_wallet_audit (
                    event_id TEXT PRIMARY KEY, actor_id TEXT REFERENCES verifyd_identities(id) ON DELETE SET NULL,
                    record_id TEXT NOT NULL, action TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
            """)
        _READY = True


def _tables(cur):
    cur.execute("""SELECT to_regclass('verifyd_shop_requests') AS requests,
                   to_regclass('verifyd_shop_champion_weeks') AS bonus,
                   to_regclass('verifyd_shop_k12_enrollment') AS k12""")
    return cur.fetchone()


def _designated_learner(user):
    # Preserve the learner boundary even before a pilot enrollment exists or
    # while the pilot is paused. A cohort entry cannot grant permission.
    return user in {v.strip() for v in os.getenv("VERIFYD_REWARDS_K12_TEST_IDS", "").split(",") if v.strip()}


def _totals(cur, user, member):
    # Preserve released installments, including older receipts without a calendar.
    # Read any existing redemption ledger without creating orders or bonus credits.
    tables = _tables(cur)
    enrollment = None
    if tables["k12"]:
        cur.execute("SELECT * FROM verifyd_shop_k12_enrollment WHERE identity_id=%s", (user,))
        enrollment = cur.fetchone()
        if enrollment and (
            not enrollment["consented_at"]
            or enrollment["revoked_at"]
            or not enrollment["guardian_id"]
        ):
            _reject(403, "guardian_consent_required")
    if not enrollment and (
        _designated_learner(user) or (member and member["state"] in ("student", "invited"))
    ):
        # Do not include adult-only reviewed Therapy receipts for linked learners.
        enrollment = {"consented_at": None}
    awards = verified_awards(cur, user, enrollment)
    receipts = {("rank", r["challenge_id"]): int(r["points"]) for r in awards}
    if tables["bonus"]:
        cur.execute(
            "SELECT week_start,points FROM verifyd_shop_champion_weeks WHERE identity_id=%s",
            (user,),
        )
        for row in cur.fetchall():
            receipts["champion", row["week_start"].isoformat()] = int(row["points"])
    waiting = credits.pending(cur, user)
    pending = sum(min(value, waiting.get(key, 0)) for key, value in receipts.items())
    earned = sum(receipts.values()) - pending
    cur.execute(
        """SELECT COALESCE(SUM(points),0) AS reserved,
                   COUNT(*) FILTER (WHERE item_id IN %s) AS claims
                   FROM vf_wallet_holds WHERE owner_id=%s AND state IN %s""",
        (CHAMPIONS, user, ACTIVE),
    )
    held = cur.fetchone()
    reserved, claims, spent = int(held["reserved"]), int(held["claims"]), 0
    if tables["requests"]:
        cur.execute(
            """SELECT points,status,items FROM verifyd_shop_requests
                       WHERE identity_id=%s AND status IN ('requested','approved','fulfilled')""",
            (user,),
        )
        for prior in cur.fetchall():
            if prior["status"] == "fulfilled":
                spent += int(prior["points"])
            else:
                reserved += int(prior["points"])
            claims += sum(
                int(x["quantity"])
                for x in prior["items"]
                if x["sku"] in ("paddlezlam-pro-set", "spikeball-standard-kit")
            )
    weeks = {}
    for r in awards:
        if not r["finished_week"] or r["challenge_id"].startswith("therapy:"):
            continue
        counts = weeks.setdefault(r["week_start"], [0, 0, 0])
        if r["kind"] == "challenge":
            counts[0] += 1
        else:
            counts[1] += 1
            if r["challenge_id"].endswith(("-explorer", "-expert", ":explorer", ":expert")):
                counts[2] += 1
    results = [week_qualification(*count) for count in weeks.values()]
    champion = {
        "qualifying_weeks": sum(a for a, b in results),
        "stretch_weeks": sum(b for a, b in results),
        "qualifying_weeks_required": 28 * (claims + 1),
        "stretch_weeks_required": 12 * (claims + 1),
    }
    return {
        "points_available": max(0, earned - reserved - spent),
        "points_earned": earned,
        "pending_points": pending,
        "points_reserved": reserved,
        "points_spent": spent,
    }, champion


def _manual_enabled():
    # Independent of checkout. Changing this cannot enable shipping or spending.
    return os.getenv("VERIFYD_WALLET_REQUESTS", "0").lower() in {"1", "true", "on"}


def _membership(cur, user):
    cur.execute("SELECT * FROM vf_wallet_members WHERE owner_id=%s", (user,))
    return cur.fetchone()


def _checkout_usage(cur, user):
    # The manual wallet also works on installations with no checkout schema.
    if not _tables(cur)["requests"]:
        return {"active": 0, "recent": 0}
    cur.execute(
        """SELECT COUNT(*) FILTER (WHERE status IN ('requested','approved')) AS active,
                  COUNT(*) FILTER (WHERE created_at >= NOW()-INTERVAL '24 hours') AS recent
           FROM verifyd_shop_requests WHERE identity_id=%s""",
        (user,),
    )
    return cur.fetchone()


def _checkout_relationship(cur, owner, guardian, *, enrolling=False):
    """Do not let a pilot allowlist override a guardian or closed membership."""
    cur.execute("SELECT to_regclass('vf_wallet_members') AS members")
    if not cur.fetchone()["members"]:
        return
    member = _membership(cur, owner)
    # A pending manual application may obtain its first consent in either
    # order. Spending remains blocked until the linked membership is active.
    pending = enrolling and member and member["state"] == "pending" and not member["guardian_id"]
    if member and not pending and (
        member["state"] != ("student" if guardian else "adult")
        or member["guardian_id"] != guardian
    ):
        _reject(403, "wallet_relationship_required")
    if guardian:
        parent = _membership(cur, guardian)
        if parent and parent["state"] in ("student", "invited"):
            _reject(403, "invalid_guardian")
        cur.execute(
            "SELECT 1 FROM vf_wallet_members WHERE guardian_id=%s AND state IN ('student','invited')",
            (owner,),
        )
        if cur.fetchone():
            _reject(403, "guardian_role_conflict")


def _queue(cur, user, operator):
    # No balances, activity details, email addresses, or raw identity IDs in a review.
    if operator:
        cur.execute("""SELECT m.id, m.state, i.handle, m.created_at
                       FROM vf_wallet_members m JOIN verifyd_identities i ON i.id=m.owner_id
                       WHERE m.state='pending' AND i.status='active' AND i.email_verified
                       ORDER BY m.created_at,m.id LIMIT 100""")
    else:
        cur.execute(
            """SELECT m.id, m.state, i.handle, m.created_at
                       FROM vf_wallet_members m JOIN verifyd_identities i ON i.id=m.owner_id
                       WHERE m.guardian_id=%s AND m.state IN ('invited','student')
                       AND i.status='active' AND i.email_verified
                       ORDER BY m.created_at,m.id LIMIT 100""",
            (user,),
        )
    members = cur.fetchall()
    if operator:
        cur.execute("""SELECT h.id,h.item_id,h.points,h.state,h.created_at,i.handle
                       FROM vf_wallet_holds h JOIN verifyd_identities i ON i.id=h.owner_id
                       WHERE h.state='requested' AND i.status='active' AND i.email_verified
                       ORDER BY h.created_at,h.id LIMIT 100""")
    else:
        cur.execute(
            """SELECT h.id,h.item_id,h.points,h.state,h.created_at,i.handle
                       FROM vf_wallet_holds h JOIN verifyd_identities i ON i.id=h.owner_id
                       JOIN vf_wallet_members m ON h.owner_id=m.owner_id
                       WHERE m.guardian_id=%s AND m.state='student' AND h.state IN %s
                       AND i.status='active' AND i.email_verified
                       ORDER BY h.created_at,h.id LIMIT 100""",
            (user, ACTIVE),
        )
    return {"members": members, "requests": cur.fetchall()}


@router.get("/wallet")
def wallet(response: Response, authorization: str | None = Header(None)):
    response.headers["Cache-Control"] = "private, no-store"
    response.headers["Vary"] = "Authorization"
    user = _auth(authorization)
    _schema()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        actor = _identity(cur, user)
        member = _membership(cur, user)
        balance, champion = _totals(cur, user, member)
        manual = _manual_enabled()
        operator = manual and _is_operator(cur, actor)
        cur.execute(
            """SELECT id,item_id,points,state,created_at FROM vf_wallet_holds
                       WHERE owner_id=%s ORDER BY (state IN %s) DESC,created_at DESC,id LIMIT 50""",
            (user, ACTIVE),
        )
        own = cur.fetchall()
        guardian = _queue(cur, user, False)
        membership = {"id": member["id"], "state": member["state"]} if member else None
        return {
            "identity_id": user,
            "balance": balance,
            "champion": champion,
            "ordering_enabled": False,
            "redemptions_enabled": False,
            "reservations_enabled": manual,
            "membership": membership,
            "requests": own,
            "guardian": guardian,
            "operator": _queue(cur, user, True) if operator else None,
        }


class WalletAction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal[
        "enroll",
        "cancel_access",
        "adult",
        "link",
        "reject_access",
        "consent",
        "revoke",
        "reserve",
        "cancel",
        "approve",
        "decline",
        "review",
        "reject",
    ]
    id: uuid.UUID | None = None
    item_id: str | None = Field(default=None, max_length=90)
    request_key: uuid.UUID | None = None
    guardian_handle: str | None = Field(default=None, max_length=80)
    verified: bool = Field(default=False, strict=True)


def _audit(cur, user, record, action):
    cur.execute(
        """INSERT INTO vf_wallet_audit(event_id,actor_id,record_id,action)
                   VALUES(%s,%s,%s,%s)""",
        (str(uuid.uuid4()), user, record, action),
    )


def _enroll(cur, user):
    existing = _membership(cur, user)
    if existing and existing["state"] != "closed":
        return
    if _checkout_usage(cur, user)["active"]:
        _reject(409, "checkout_request_pending")
    cur.execute(
        """SELECT count(*) AS n FROM vf_wallet_audit WHERE actor_id=%s
                   AND action='enroll' AND created_at>NOW()-INTERVAL '24 hours'""",
        (user,),
    )
    if cur.fetchone()["n"] >= 3:
        _reject(429, "daily_request_limit")
    record = str(uuid.uuid4())
    cur.execute(
        """INSERT INTO vf_wallet_members(id,owner_id,state) VALUES(%s,%s,'pending')
                   ON CONFLICT(owner_id) DO UPDATE SET id=excluded.id,guardian_id=NULL,
                   state='pending',created_at=NOW(),updated_at=NOW()""",
        (record, user),
    )
    _audit(cur, user, record, "enroll")


def _learner(cur, user):
    if not _tables(cur)["k12"]:
        return None
    cur.execute("SELECT * FROM verifyd_shop_k12_enrollment WHERE identity_id=%s", (user,))
    return cur.fetchone()


def _check_relationship(cur, owner, guardian):
    # A reviewed relationship may not override an existing learner restriction.
    _identity(cur, owner)
    if _designated_learner(owner) and not guardian:
        _reject(403, "guardian_required")
    if guardian and _designated_learner(guardian):
        _reject(403, "invalid_guardian")
    prior = _learner(cur, owner)
    if prior and (
        not guardian
        or guardian != prior["guardian_id"]
        or not prior["consented_at"]
        or prior["revoked_at"]
    ):
        _reject(403, "prior_consent_required")
    if guardian:
        if _tables(cur)["k12"]:
            cur.execute(
                "SELECT 1 FROM verifyd_shop_k12_enrollment WHERE guardian_id=%s AND revoked_at IS NULL",
                (owner,),
            )
            if cur.fetchone():
                _reject(403, "guardian_role_conflict")
        _identity(cur, guardian)
        parent = _membership(cur, guardian)
        if _learner(cur, guardian) or (parent and parent["state"] in ("student", "invited")):
            _reject(403, "invalid_guardian")
        cur.execute(
            "SELECT 1 FROM vf_wallet_members WHERE guardian_id=%s AND state IN ('student','invited')",
            (owner,),
        )
        if cur.fetchone():
            _reject(403, "guardian_role_conflict")


def _close_membership(cur, user, member, action):
    cur.execute(
        """UPDATE vf_wallet_holds SET state='cancelled',updated_at=NOW()
                   WHERE owner_id=%s AND state IN %s RETURNING id""",
        (member["owner_id"], ACTIVE),
    )
    for row in cur.fetchall():
        _audit(cur, user, row["id"], "release")
    cur.execute(
        """UPDATE vf_wallet_members SET state='closed',guardian_id=NULL,updated_at=NOW()
                   WHERE id=%s""",
        (member["id"],),
    )
    _audit(cur, user, member["id"], action)


def _change_access(cur, user, owner, payload, operator):
    action = payload.action
    member = _membership(cur, owner)
    if not member or member["id"] != str(payload.id) or member["state"] == "closed":
        _reject(404, "unavailable")
    guardian = member["guardian_id"]
    if (
        action == "cancel_access"
        and user == owner
        or action == "revoke"
        and user == guardian
        and member["state"] in ("invited", "student")
    ):
        state = "closed"
    elif action == "consent" and user == guardian and member["state"] == "invited":
        state = "student"
    elif operator and user != owner and member["state"] == "pending":
        _identity(cur, owner)
        if action == "reject_access":
            state = "closed"
        elif action == "adult" and payload.verified:
            state = "adult"
        elif action == "link" and payload.verified and payload.guardian_handle:
            handle = payload.guardian_handle.strip().lstrip("@").lower()
            cur.execute(
                """SELECT id,handle_lower,email_lower,email_verified,status FROM verifyd_identities
                           WHERE handle_lower=%s""",
                (handle,),
            )
            row = cur.fetchone()
            if not _valid(row) or row["id"] in (owner, user):
                _reject(422, "invalid_guardian")
            guardian, state = row["id"], "invited"
        else:
            _reject(422, "verification_required")
    else:
        _reject(403, "not_permitted")
    if state == "closed":
        _close_membership(cur, user, member, action)
        if action in ("cancel_access", "revoke") and _tables(cur)["requests"]:
            prior = _learner(cur, owner)
            if prior and (user == owner or user == prior["guardian_id"]):
                from verifyd_rewards_shop import _revoke

                _revoke(cur, owner, user)
            elif _checkout_usage(cur, owner)["active"]:
                # Adult cancellation is allowed only before operator approval.
                # Do not turn a membership change into an operator decline.
                _reject(409, "checkout_request_pending")
        return
    _check_relationship(cur, owner, guardian)
    cur.execute(
        """UPDATE vf_wallet_members SET state=%s,guardian_id=%s,updated_at=NOW()
                   WHERE id=%s""",
        (state, guardian, member["id"]),
    )
    _audit(cur, user, member["id"], action)


def _reserve(cur, user, payload):
    item = payload.item_id
    if not payload.request_key or item not in PRICES:
        _reject(422, "invalid_request")
    key = str(payload.request_key)
    cur.execute("SELECT item_id FROM vf_wallet_holds WHERE owner_id=%s AND nonce=%s", (user, key))
    replay = cur.fetchone()
    if replay:
        if replay["item_id"] != item:
            _reject(409, "request_conflict")
        return
    member = _membership(cur, user)
    if not member or member["state"] not in ("student", "adult"):
        _reject(403, "eligibility_required")
    if member["state"] == "student" and not member["guardian_id"]:
        _reject(403, "guardian_required")
    _check_relationship(cur, user, member["guardian_id"])
    cur.execute(
        """SELECT count(*) FILTER (WHERE state IN %s) AS open_count,
                   count(*) FILTER (WHERE created_at>=NOW()-INTERVAL '24 hours') AS recent,
                   bool_or(item_id=%s AND state IN %s) AS same_item
                   FROM vf_wallet_holds WHERE owner_id=%s""",
        (ACTIVE, item, ACTIVE, user),
    )
    limits = cur.fetchone()
    if limits["same_item"]:
        _reject(409, "already_reserved")
    checkout = _checkout_usage(cur, user)
    if checkout["active"]:
        _reject(409, "checkout_request_pending")
    if limits["open_count"] >= 3 or limits["recent"] + checkout["recent"] >= 3:
        _reject(429, "daily_request_limit")
    balance, champ = _totals(cur, user, member)
    if balance["points_available"] < PRICES[item]:
        _reject(409, "insufficient_points")
    if item in CHAMPIONS and (
        champ["qualifying_weeks"] < champ["qualifying_weeks_required"]
        or champ["stretch_weeks"] < champ["stretch_weeks_required"]
    ):
        _reject(409, "champion_weeks_required")
    record = str(uuid.uuid4())
    state = "guardian" if member["state"] == "student" else "requested"
    cur.execute(
        """INSERT INTO vf_wallet_holds(id,owner_id,nonce,item_id,points,state)
                   VALUES (%s,%s,%s,%s,%s,%s)""",
        (record, user, key, item, PRICES[item], state),
    )
    _audit(cur, user, record, "reserve")


def _change_hold(cur, user, owner, payload, operator):
    record = str(payload.id)
    action = payload.action
    cur.execute("SELECT state FROM vf_wallet_holds WHERE id=%s AND owner_id=%s", (record, owner))
    hold = cur.fetchone()
    if not hold:
        _reject(404, "unavailable")
    old = hold["state"]
    member = _membership(cur, owner)
    if action == "cancel" and user == owner and old in ACTIVE:
        new = "cancelled"
    elif (
        member
        and member["state"] == "student"
        and user == member["guardian_id"]
        and old in ACTIVE
        and action == "decline"
    ):
        new = "declined"
    elif (
        member
        and member["state"] == "student"
        and user == member["guardian_id"]
        and old == "guardian"
        and action == "approve"
    ):
        _check_relationship(cur, owner, user)
        new = "requested"
    elif (
        operator
        and user != owner
        and member
        and member["state"] in ("student", "adult")
        and old == "requested"
        and action in ("review", "reject")
    ):
        if action == "review":
            if member["state"] == "student" and not member["guardian_id"]:
                _reject(403, "guardian_required")
            _check_relationship(cur, owner, member["guardian_id"])
        new = "reviewed" if action == "review" else "declined"
    else:
        _reject(409, "review_unavailable")
    cur.execute("UPDATE vf_wallet_holds SET state=%s,updated_at=NOW() WHERE id=%s", (new, record))
    _audit(cur, user, record, action)


@router.post("/wallet/action")
def wallet_action(
    payload: WalletAction, response: Response, authorization: str | None = Header(None)
):
    response.headers["Cache-Control"] = "private, no-store"
    user = _auth(authorization)
    if not _manual_enabled() and payload.action not in (
        "cancel",
        "cancel_access",
        "revoke",
        "decline",
    ):
        _reject(403, "requests_paused")
    _schema()
    with get_db() as conn:
        cur = conn.cursor()
        actor = _identity(cur, user)
        action = payload.action
        operator = _is_operator(cur, actor)
        if action in ("adult", "link", "reject_access", "review", "reject") and not operator:
            _reject(403, "operator_required")
        member_action = action in (
            "cancel_access",
            "adult",
            "link",
            "reject_access",
            "consent",
            "revoke",
        )
        if action in ("enroll", "reserve"):
            if operator:
                _reject(403, "operator_only")
            owner = user
        else:
            if not payload.id:
                _reject(422, "record_required")
            if member_action:
                cur.execute(
                    "SELECT owner_id FROM vf_wallet_members WHERE id=%s", (str(payload.id),)
                )
            else:
                cur.execute("SELECT owner_id FROM vf_wallet_holds WHERE id=%s", (str(payload.id),))
            row = cur.fetchone()
            if not row:
                _reject(404, "unavailable")
            owner = row["owner_id"]
        # Same transaction-scoped lock used by credits. Recheck ownership and state
        # after locking so concurrent approval, cancellation, and retries serialize.
        if action in ("adult", "link", "consent", "cancel_access", "revoke", "reject_access"):
            # Avoid races assigning the same person as both learner and guardian.
            cur.execute("SELECT pg_advisory_xact_lock(hashtext('vf:wallet:relationships'))")
        # Checkout takes the identity lock before the shared credit lock. Keep
        # that order for withdrawals that also restore checkout stock.
        cur.execute("SELECT id FROM verifyd_identities WHERE id=%s FOR NO KEY UPDATE", (owner,))
        if not cur.fetchone():
            _reject(404, "unavailable")
        credits.lock(cur, owner)
        actor = _identity(cur, user)
        operator = _is_operator(cur, actor)
        if action == "enroll":
            _enroll(cur, user)
        elif action == "reserve":
            _reserve(cur, user, payload)
        elif member_action:
            _change_access(cur, user, owner, payload, operator)
        else:
            _change_hold(cur, user, owner, payload, operator)
    return {"ok": True, "identity_id": user}
