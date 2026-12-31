"""Shared, request-only VeriFYD rewards shop. Disabled until reviewed.
Uses the existing server-awarded achievement ledger without decrementing rank.
No payments or supplier orders. Optional guarded fulfillment uses encrypted shipping and a durable alert outbox.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import threading
import uuid
from datetime import date
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, BackgroundTasks, Header, HTTPException, Query, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator
from database import get_db
import trust_point_credits as credits
import verifyd_shared_wallet as manual_wallet

router = APIRouter(prefix="/shop", tags=["VeriFYD Rewards Shop"])
FLAG = "VERIFYD_REWARDS_SHOP_ENABLED"
PUBLIC = "VERIFYD_REWARDS_SHOP_PUBLIC_ENABLED"
CHAMPION_FLAG = "VERIFYD_REWARDS_CHAMPION_ENABLED"
CHAMPION_START = "VERIFYD_REWARDS_CHAMPION_START_DATE"
THERAPY_CHAMPION_PILOT_FLAG = "VERIFYD_REWARDS_CHAMPION_THERAPY_PILOT_ENABLED"
# No public rollout: named fictional cohorts only, with separate guardian controls.
K12_FLAG = "VERIFYD_REWARDS_K12_TEST_ENABLED"
K12_POLICY = "rewards-k12-v1-test"
K12_IDS = "VERIFYD_REWARDS_K12_TEST_IDS"
GUARDIAN_IDS = "VERIFYD_REWARDS_K12_TEST_GUARDIAN_IDS"
CHAMPION_POINTS = 10000
SHIPPING_FLAG = "VERIFYD_REWARDS_SHOP_FULFILLMENT_ENABLED"
ALERT_FLAG = "VERIFYD_REWARDS_SHOP_ALERTS_ENABLED"
SHIPPING_KEY = "VERIFYD_REWARDS_SHOP_SHIPPING_KEY"
ALERT_TO = "support@vfvid.com"
CHAMPION_WEEKS = 28
CHAMPION_STRETCH_WEEKS = 12
WEEKLY_REWARD_POINTS = 160
ARCADE_GAMES = frozenset(("pattern","logic","word","route","mosaic","math-orbit","eco-explorer","story-sleuth","map-quest","code-runner","budget-boss"))
MISSION_GAMES = frozenset(("mars-rescue","media-detective","debate-duel","design-lab"))
GAME_LEVEL_POINTS = {"beginner":10,"explorer":25,"expert":50}
# Current reviewed homework catalog; future assignments require server review.
HOMEWORK_IDS = frozenset(("k2-math-add","k2-ela-story","k2-science-plants","k2-social-community","g35-math-fractions","g35-ela-main-idea","g35-science-erosion","g35-social-maps","g68-math-ratios","g68-ela-claims","g68-science-ecosystem","g68-social-sources","g912-math-linear","g912-ela-rhetoric","g912-science-carbon","g912-social-civics"))
UUID_PATTERN=r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
PREMIUM_SKUS = frozenset(("paddlezlam-pro-set", "spikeball-standard-kit"))
# Separate review ceiling for the two specifically approved premium SKUs.
# This is not purchase authority; no purchasing or payments are implemented.
PREMIUM_LANDED_CAP = 10000
_READY = False
_LOCK = threading.Lock()
CATALOG = {
    "notebook": dict(name="A5 pocket journal", category="School", grades="Grades 4–12", points=300,
        description="Compact A5 journal with a secure elastic closure for notes and ideas.",
        supplier="Sheng Kang Industrial (HK) Limited", cost_range_cents=[70,78], moq=10,
        source="https://www.alibaba.com/product-detail/High-Quality-Custom-LOGO-PU-Notebook_1601713464851.html"),
    "pencils": dict(name="Mini colored pencils", category="Creative", grades="Grades K–8 (age review required)", points=200,
        description="A small boxed set of colored pencils for drawing and doodling.",
        supplier="Sheng Kang Industrial (HK) Limited", cost_range_cents=[20,53], moq=10,
        source="https://www.alibaba.com/product-detail/6-color-12-color-Mini-Colored_1601743908279.html"),
    "slide-puzzle": dict(name="Animal sliding puzzle", category="Games", grades="Grades 3–8 (age review required)", points=250,
        description="Slide tiles in a compact tray to rearrange an animal picture.",
        supplier="Yiwu Yuyang Crafts Co., Ltd.", cost_range_cents=[30,38], moq=10,
        source="https://www.alibaba.com/product-detail/Animal-Sliding-Puzzle-Huarongdao-Maze-Educational_1601900143925.html"),
    "sketchbook": dict(name="Spiral sketchbook", category="Creative", grades="Grades K–12", points=500,
        description="A4 spiral-bound drawing pad with a kraft cover for sketches and activities.",
        supplier="Yiwu Xinyi Culture Products Co., Ltd.", cost_range_cents=[145,210], moq=10,
        source="https://www.alibaba.com/product-detail/A4-60-Pages-160gsm-Sketchpad-Spiral_1600717863761.html"),
    "art-kit": dict(name="Drawing activity kit", category="Creative", grades="Grades 3–12 (age review required)", points=800,
        description="Assorted drawing and coloring materials in a portable art set.",
        supplier="Shenzhen Huiboxin Electronics Co., Ltd.", cost_range_cents=[190,230], moq=10,
        source="https://www.alibaba.com/product-detail/86pcs-Children-Pencil-Drawing-Tools-Painting_1601261465686.html"),
    "jump-rope": dict(name="Cotton jump rope", category="Sports", grades="Grades K–7 (age review required)", points=400,
        description="Wood-handle braided skipping rope for supervised recess and fitness.",
        supplier="Hainan Muwan International Trade Co., Ltd.", cost_range_cents=[79,79], moq=1,
        source="https://www.alibaba.com/product-detail/Cartoon-Wooden-Handle-Cotton-Braided-Skipping_1601590635191.html"),
    "catch-set": dict(name="Throw-and-catch game", category="Sports", grades="Grades K–6 (age review required)", points=500,
        description="Plastic catch-and-throw sports kit for partner play.",
        supplier="Shantou Chenghai Longxiang Toy Industry Co., Ltd.", cost_range_cents=[103,103], moq=1,
        source="https://www.alibaba.com/product-detail/Kids-Outdoor-Games-for-Birthday-Party_1601438023367.html"),
    "training-cones": dict(name="Agility cones (10)", category="Sports", grades="Grades K–12 (age review required)", points=400,
        description="Ten flexible disc markers for PE courses and sports drills.",
        supplier="Hunan Huian Sports Co., Ltd.", cost_range_cents=[80,80], moq=1,
        source="https://www.alibaba.com/product-detail/Factory-Wholesale-Custom-Logo-Training-Cones_1601538917211.html"),
    "badminton": dict(name="Badminton rackets (pair)", category="Sports", grades="Grades 4–12 (age review required)", points=800,
        description="Two training rackets for partner play; confirm shuttlecock separately.",
        supplier="Hangzhou Super Sports Goods Co., Ltd.", cost_range_cents=[205,205], moq=1,
        source="https://www.alibaba.com/product-detail/Factory-Direct-Badminton-Rackets-with-T_1601437762830.html"),
    "volleyball": dict(name="Soft training volleyball", category="Sports", grades="Grades 4–12 (age review required)", points=700,
        description="Size 5 training volleyball for supervised skills and team play.",
        supplier="Nanjing Allshing Trade Company Limited", cost_range_cents=[160,160], moq=2,
        source="https://www.alibaba.com/product-detail/Wholesale-Soft-Official-Volleyball-for-Indoor_1601383073909.html"),
    "flying-disc": dict(name="175 g flying disc", category="Sports", grades="Grades 6–12 (age review required)", points=1000,
        description="Full-weight throwing disc for supervised outdoor passing games.",
        supplier="Cangnan County Keyin Craft Co., Ltd.", cost_range_cents=[329,329], moq=1,
        source="https://www.alibaba.com/product-detail/Aisenwer-Professional-Plate-175g-Graffiti-Flying_1601523426559.html"),
    "soccer-ball": dict(name="Size 4 or 5 soccer ball", category="Sports", grades="Grades 3–12 (age review required)", points=1400,
        description="Training football for dribbling and passing; select the age-appropriate size.",
        supplier="Henan Tuoyu Information Technology Co., Ltd.", cost_range_cents=[470,470], moq=1,
        source="https://www.alibaba.com/product-detail/Factory-Football-Wholesale-Custom-Logo-Official_1601834585679.html"),
    "beanbag-target": dict(name="Beanbag target toss", category="Sports", grades="Grades K–6 (age review required)", points=1100,
        description="Double-sided baseball-themed target and soft toss bags; confirm contents.",
        supplier="Shenzhen Huanyue Toys Co., Ltd.", cost_range_cents=[344,344], moq=2,
        source="https://www.alibaba.com/product-detail/New-Toss-Game-Kids-Throw-Sandbags_1601981125844.html"),
    "pickleball": dict(name="Wooden pickleball kit", category="Sports", grades="Grades 5–12 (age review required)", points=1700,
        description="Two wooden paddles, four balls and a carry bag (confirm exact variant).",
        supplier="Hangzhou Super Sports Goods Co., Ltd.", cost_range_cents=[554,554], moq=1,
        source="https://www.alibaba.com/product-detail/Pickleball-Equipments-Paddle-Set-with-Wooden_1601612539190.html"),
    "roundnet": dict(name="Roundnet game kit (generic)", category="Sports", grades="Grades 5–12 (age review required)", points=2400,
        description="Generic round net game kit for team rallies; not branded Spikeball.",
        supplier="Ningbo Lontime Leisure Products Co., Ltd.", cost_range_cents=[800,800], moq=2,
        source="https://www.alibaba.com/product-detail/Outdoor-Beach-Ball-Games-3-Ball_1601157973153.html"),
    "basketball": dict(name="Basketball (select size)", category="Sports", grades="Grades 3–12 (age review required)", points=2500,
        description="Basketball listed in sizes 5, 6 and 7; choose appropriate size.",
        supplier="Henan Gelee Sports Goods Co., Ltd.", cost_range_cents=[850,850], moq=1,
        source="https://www.alibaba.com/product-detail/Hot-Selling-Customize-Your-Own-Basketball_1601017428097.html"),
    "tic-tac-toe": dict(name="Wooden tic-tac-toe", category="Games", grades="Grades K–5 (age review required)", points=250,
        description="Portable X-and-O board for two-player turn-taking.",
        supplier="Hainan Muwan International Trade Co., Ltd.", cost_range_cents=[45,45], moq=10,
        source="https://www.alibaba.com/product-detail/Fun-Family-Wooden-Tic-Tac-Toe_1601611145088.html"),
    "hex-puzzle": dict(name="Wooden hexagon shape puzzle", category="Games", grades="Grades 3–8 (age review required)", points=700,
        description="Eleven irregular blocks to arrange in a hexagonal tray.",
        supplier="Hubei Lifang Culture Co., Ltd.", cost_range_cents=[60,225], moq=3,
        source="https://www.alibaba.com/product-detail/Wooden-Hexagonal-Tangram-Puzzle-11-Piece_1601993799893.html"),
    "four-in-row": dict(name="Wooden four-in-a-row", category="Games", grades="Grades 3–12 (age review required)", points=1700,
        description="Two-player wooden strategy game with drop-in playing pieces.",
        supplier="Guizhou Yicheng Xinye Trading Co., Ltd.", cost_range_cents=[339,579], moq=1,
        source="https://www.alibaba.com/product-detail/High-Quality-Wooden-4-Row-Game_1601757282455.html"),
    "table-tennis": dict(name="Beginner table-tennis racket", category="Sports", grades="Grades 4–12 (age review required)", points=1100,
        description="Lightweight practice racket; ball, net and other equipment not assumed.",
        supplier="HK CX SILICONE PRODUCTS LIMITED", cost_range_cents=[126,370], moq=5,
        source="https://www.alibaba.com/product-detail/Popular-Beginner-Training-Table-Tennis-Rackets_1601709980574.html"),
    "chess-checkers": dict(name="Folding chess/checkers board", category="Games", grades="Grades 3–12 (age review required)", points=1100,
        description="Foldable strategy board game; verify chess/checkers pieces and no loose magnets.",
        supplier="Zhejiang Tongcheng Toys Co., Ltd.", cost_range_cents=[90,350], moq=1,
        source="https://www.alibaba.com/product-detail/Checkers-Folding-International-Chess-Set-Wooden_62116884114.html"),
    "rookie21": dict(name="PaddleZlam Rookie 21", category="Sports", grades="Grades 3–12 (age review required)", points=3000,
        description="One adjustable-string Rookie 21 racket, sold separately; no ball or game set included.",
        supplier="PaddleZlam (your own brand)", cost_range_cents=[999,999], moq=1,
        source="https://paddlezlam.com/shop/ultimate-paddlezlam-racket"),
    "paddlezlam-pro-set": dict(name="Ultimate PaddleZlam Pro Series game set", category="Champion", grades="Grades 4–12 (age review required)", points=CHAMPION_POINTS,
        description="Champion reward: complete four-player set with four paddles, two balls, two cones, bag and quick guide.",
        supplier="PaddleZlam (official)", cost_range_cents=[6900,6900], moq=1,
        source="https://paddlezlam.com/shop/ultimate-paddlezlam"),
    "spikeball-standard-kit": dict(name="Spikeball Standard Kit (3-ball)", category="Champion", grades="Grades 5–12 (age review required)", points=CHAMPION_POINTS,
        description="Champion reward: genuine branded roundnet game kit with three balls.",
        supplier="Spikeball (official)", cost_range_cents=[7499,7499], moq=1,
        source="https://www.spikeball.com/products/standard-kit-3-ball"),
}
# Quoted merchandise prices are research only, not approved stock or landed costs.
# Every product starts disabled. Prices are versioned in immutable request lines.
CART_MAX = 5
IMAGE_RE = re.compile(r"^/static/rewards-shop/[a-zA-Z0-9_-]+\.(?:webp|png|jpg|jpeg)$")
_APPROVED_IMAGE_DIR = Path(__file__).resolve().parent / "static" / "rewards-shop"


def _approved_image_exists(image: str) -> bool:
    """Only compare a request value to trusted directory entries; never use it as a path.

    The operator reviews the photo and its rights separately. Reject directories,
    symlinks (including links pointing inside the directory), and missing assets.
    The directory is fixed by deployment, not selected by the request.
    """
    if not IMAGE_RE.fullmatch(image):
        return False
    try:
        with os.scandir(_APPROVED_IMAGE_DIR) as entries:
            for entry in entries:
                if "/static/rewards-shop/" + entry.name == image:
                    return entry.is_file(follow_symlinks=False)
    except OSError:
        return False
    return False


def _flag(name):
    return os.getenv(name, "0").strip().lower() in {"1", "true", "yes", "on"}


def enabled():
    return _flag(FLAG)


def _ids(name):
    return {x.strip() for x in os.getenv(name, "").split(",") if x.strip()}


def _eligible(user):
    return (user in _ids("VERIFYD_REWARDS_SHOP_PILOT_IDS") and user not in _ids(K12_IDS)
            and user not in _ids(GUARDIAN_IDS) and user not in _ids("VERIFYD_REWARDS_SHOP_ADMIN_IDS")) or _minor_pilot(user)


def _minor_pilot(user):
    return (_flag(K12_FLAG) and not _flag(PUBLIC) and user in _ids(K12_IDS)
            and user not in _ids("VERIFYD_REWARDS_SHOP_PILOT_IDS")
            and user not in _ids(GUARDIAN_IDS) and user not in _ids("VERIFYD_REWARDS_SHOP_ADMIN_IDS"))


def _guardian_pilot(user):
    return (_flag(K12_FLAG) and not _flag(PUBLIC) and user in _ids(GUARDIAN_IDS)
            and user not in _ids(K12_IDS) and user not in _ids("VERIFYD_REWARDS_SHOP_PILOT_IDS")
            and user not in _ids("VERIFYD_REWARDS_SHOP_ADMIN_IDS"))


def fail(code, reason):
    raise HTTPException(code, detail={"error": reason})


def _owner(authorization, admin=False, guardian=False, access_probe=False):
    from trust_voice_ranks import enabled as ranking_enabled
    from trust_voice_signaling import _verify_token, _identity_by_id
    if not enabled() or not ranking_enabled():
        fail(404, "rewards_shop_unavailable")
    if not authorization or not authorization.lower().startswith("bearer "):
        fail(401, "session_required")
    p = _verify_token(authorization.split(" ", 1)[1].strip())
    # Exclude app-review, guest and legacy unrevocable credentials.
    if p.get("purpose") != "trust_voice_session" or not p.get("session_id"):
        fail(403, "rewards_shop_session_not_supported")
    if p.get("simulation_only") or p.get("app_review") or p.get("demo"):
        fail(403, "rewards_shop_session_not_supported")
    user = str(p.get("identity_id") or "")
    row = _identity_by_id(user)
    if not row or row.get("status") != "active" or row.get("email_verified") is not True:
        fail(401, "session_required")
    if admin:
        if user not in _ids("VERIFYD_REWARDS_SHOP_ADMIN_IDS"):
            fail(403, "shop_operator_required")
    elif guardian:
        if not _guardian_pilot(user):
            fail(403, "shop_guardian_required")
    elif not access_probe and not _eligible(user):
        fail(403, "rewards_shop_pilot_only")
    schema()
    return user


def schema():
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
            cur.execute("SELECT pg_advisory_xact_lock(hashtext('verifyd_rewards_shop_v1'))")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_shop_rank_evidence ON verifyd_circle_rank_awards(evidence_ref) WHERE kind='game'")
            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_shop_inventory(
                sku TEXT PRIMARY KEY, stock INTEGER NOT NULL DEFAULT 0 CHECK(stock >= 0),
                enabled BOOLEAN NOT NULL DEFAULT FALSE, landed_cents INTEGER,
                approved_image TEXT, updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW())""")
            # Upgrade the previous $9.99 check to a named, SKU-scoped constraint.
            # The original check retains the same cap for all other SKUs.
            cur.execute("""ALTER TABLE verifyd_shop_inventory
                DROP CONSTRAINT IF EXISTS verifyd_shop_inventory_landed_cents_check""")
            cur.execute("""DO $$ BEGIN
                IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname='verifyd_shop_landed_cap_v2'
                    AND conrelid='verifyd_shop_inventory'::regclass) THEN
                    ALTER TABLE verifyd_shop_inventory ADD CONSTRAINT verifyd_shop_landed_cap_v2 CHECK
                    (landed_cents BETWEEN 1 AND CASE WHEN sku IN ('paddlezlam-pro-set','spikeball-standard-kit') THEN 10000 ELSE 999 END);
                END IF;
            END $$""")
            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_shop_champion_program(
                singleton BOOLEAN PRIMARY KEY CHECK(singleton),
                start_date DATE NOT NULL CHECK(EXTRACT(ISODOW FROM start_date)=1))""")
            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_shop_champion_weeks(
                identity_id TEXT NOT NULL REFERENCES verifyd_identities(id) ON DELETE CASCADE,
                week_start DATE NOT NULL CHECK(EXTRACT(ISODOW FROM week_start)=1),
                stretch BOOLEAN NOT NULL, points INTEGER NOT NULL CHECK(points=160),
                credited_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                PRIMARY KEY(identity_id,week_start))""")
            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_shop_requests(
                request_id TEXT PRIMARY KEY, identity_id TEXT NOT NULL REFERENCES verifyd_identities(id) ON DELETE CASCADE,
                idempotency_key TEXT NOT NULL, fingerprint TEXT NOT NULL,
                items JSONB NOT NULL, points INTEGER NOT NULL CHECK(points > 0),
                status TEXT NOT NULL DEFAULT 'requested' CHECK(status IN
                ('requested','approved','fulfilled','cancelled','declined')),
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                UNIQUE(identity_id,idempotency_key))""")
            cur.execute("""CREATE INDEX IF NOT EXISTS idx_verifyd_shop_owner ON
                           verifyd_shop_requests(identity_id,created_at DESC)""")
            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_shop_events(
                event_id TEXT PRIMARY KEY, request_id TEXT NOT NULL REFERENCES verifyd_shop_requests(request_id) ON DELETE CASCADE,
                actor_id TEXT NOT NULL, status TEXT NOT NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT NOW())""")
            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_shop_inventory_events(
                event_id TEXT PRIMARY KEY, sku TEXT NOT NULL REFERENCES verifyd_shop_inventory(sku),
                actor_id TEXT NOT NULL, delta INTEGER NOT NULL, landed_cents INTEGER NOT NULL,
                enabled BOOLEAN NOT NULL, approved_image TEXT NOT NULL,
                premium_budget_reviewed BOOLEAN NOT NULL DEFAULT FALSE,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW())""")
            cur.execute("""ALTER TABLE verifyd_shop_inventory_events
                ADD COLUMN IF NOT EXISTS premium_budget_reviewed BOOLEAN NOT NULL DEFAULT FALSE""")
            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_shop_k12_enrollment(
                identity_id TEXT PRIMARY KEY REFERENCES verifyd_identities(id) ON DELETE CASCADE,
                guardian_id TEXT REFERENCES verifyd_identities(id) ON DELETE SET NULL,
                grade SMALLINT NOT NULL CHECK(grade BETWEEN 0 AND 12),
                review_ref UUID NOT NULL UNIQUE, reviewed_by TEXT NOT NULL,
                reviewed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                consent_version TEXT, consented_at TIMESTAMPTZ, revoked_at TIMESTAMPTZ,
                CHECK(guardian_id IS NULL OR guardian_id <> identity_id))""")
            cur.execute("""ALTER TABLE verifyd_shop_requests ADD COLUMN IF NOT EXISTS k12_guardian_required BOOLEAN NOT NULL DEFAULT FALSE,
                ADD COLUMN IF NOT EXISTS guardian_approved_at TIMESTAMPTZ""")
            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_shop_shipping(
                request_id TEXT PRIMARY KEY REFERENCES verifyd_shop_requests(request_id) ON DELETE CASCADE,
                sealed TEXT NOT NULL, submitted_by TEXT NOT NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT NOW())""")
            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_shop_alerts(
                request_id TEXT PRIMARY KEY REFERENCES verifyd_shop_requests(request_id) ON DELETE CASCADE,
                state TEXT NOT NULL DEFAULT 'pending' CHECK(state IN ('pending','sending','sent','uncertain','cancelled')),
                provider_message_id TEXT, created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW())""")
            # Account deletion must not be blocked or strand reserved inventory.
            cur.execute("""CREATE OR REPLACE FUNCTION verifyd_shop_release_on_delete()
                RETURNS trigger LANGUAGE plpgsql AS $$
                DECLARE line jsonb;
                BEGIN
                    IF OLD.status IN ('requested','approved') THEN
                        FOR line IN SELECT value FROM jsonb_array_elements(OLD.items) ORDER BY value->>'sku' LOOP
                            UPDATE verifyd_shop_inventory SET stock=stock+(line->>'quantity')::integer,updated_at=NOW()
                            WHERE sku=line->>'sku';
                        END LOOP;
                    END IF;
                    RETURN OLD;
                END $$""")
            cur.execute("""DO $$ BEGIN
                IF NOT EXISTS (SELECT 1 FROM pg_trigger WHERE tgname='verifyd_shop_delete_release'
                    AND tgrelid='verifyd_shop_requests'::regclass) THEN
                    CREATE TRIGGER verifyd_shop_delete_release BEFORE DELETE ON verifyd_shop_requests
                    FOR EACH ROW EXECUTE FUNCTION verifyd_shop_release_on_delete();
                END IF;
                END $$""")
            for sku in CATALOG:
                cur.execute("INSERT INTO verifyd_shop_inventory(sku) VALUES(%s) ON CONFLICT DO NOTHING",(sku,))
        _READY = True


def champion_start(cur):
    # All users use the same reviewed program start. Once stored, changing the
    # launch environment variable cannot backdate or reset it.
    if not _flag(CHAMPION_FLAG):
        return None
    try:
        configured = date.fromisoformat(os.getenv(CHAMPION_START,""))
    except ValueError:
        return None
    if configured.weekday() != 0:
        return None
    cur.execute("SELECT start_date FROM verifyd_shop_champion_program WHERE singleton=TRUE")
    row=cur.fetchone()
    if not row:
        cur.execute("""INSERT INTO verifyd_shop_champion_program(singleton,start_date)
            VALUES(TRUE,%s) ON CONFLICT(singleton) DO NOTHING""",(configured,))
        cur.execute("SELECT start_date FROM verifyd_shop_champion_program WHERE singleton=TRUE")
        row=cur.fetchone()
    persisted=row["start_date"]
    # Fail closed for new credits/redemptions on configuration mismatch.
    return persisted if persisted == configured else None


def week_qualification(assignments, games, advanced_games):
    qualified = assignments >= 3 or (assignments >= 2 and games >= 1)
    stretch = qualified and (assignments >= 4 or (assignments >= 2 and advanced_games >= 1))
    return qualified, stretch


def therapy_champion_pilot_eligible(user):
    # Existing Therapy Practice is an adult-only, nonclinical pilot. This
    # additional qualification path is restricted to a named shop pilot
    # identity, even if the ordinary shop is widened. Public/minor eligibility
    # requires a separate, reviewed consent and privacy implementation.
    return (_flag(THERAPY_CHAMPION_PILOT_FLAG) and not _flag(PUBLIC)
            and user in _ids("VERIFYD_REWARDS_SHOP_PILOT_IDS") and user not in _ids(K12_IDS))


# Select once per stable server challenge AND once per completion receipt.
# Require an identity-bound review receipt for assignments; restrict physical
# rewards to reviewed practice and verified educational/game producers.
# This does not rewrite existing lifelong rank. Self-reported Studio actions
# are deliberately excluded from cash-equivalent physical reward eligibility.
def verified_awards(cur,user,enrollment):
    earliest=enrollment["consented_at"] if enrollment else None
    cur.execute("""SELECT a.challenge_id,a.kind,a.points,a.evidence_ref,a.created_at,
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
        ORDER BY created_at,challenge_id,evidence_ref,points""",(user,earliest,earliest))
    seen_challenges=set();seen_evidence=set();eligible=[]
    for r in cur.fetchall():
        challenge,evidence,kind,points=r["challenge_id"],r["evidence_ref"],r["kind"],r["points"]
        approved=False
        if kind=="challenge":
            if challenge.startswith("classroom:"):
                approved=1<=points<=5 and evidence=="classroom-review:"+challenge.removeprefix("classroom:")+":"+user
            elif challenge.startswith("homework:"):
                approved=points==60 and challenge.removeprefix("homework:") in HOMEWORK_IDS and evidence=="verified-homework:"+user+":"+challenge.removeprefix("homework:")
            elif not enrollment and challenge.startswith("therapy:practice:") and 1<=points<=5:
                task=challenge.removeprefix("therapy:practice:")
                approved=bool(re.fullmatch(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",task)
                             and evidence=="practice-review:"+task+":"+user)
        elif kind=="game":
            if challenge.startswith("arcade-"):
                game,_,level=challenge.removeprefix("arcade-").rpartition("-")
                approved=bool(game in ARCADE_GAMES and GAME_LEVEL_POINTS.get(level)==points
                             and re.fullmatch("arcade-session:"+UUID_PATTERN,evidence))
            elif challenge.startswith("mission:"):
                game,_,level=challenge.removeprefix("mission:").rpartition(":")
                approved=bool(game in MISSION_GAMES and GAME_LEVEL_POINTS.get(level)==points
                             and re.fullmatch("ranked-mission-session:"+UUID_PATTERN,evidence))
                # Actual producer uses canonical level names; malformed or
                # unreviewed source/difficulty entries do not earn shop points.
        if not approved or challenge in seen_challenges or evidence in seen_evidence:continue
        seen_challenges.add(challenge);seen_evidence.add(evidence)
        eligible.append(r)
    return eligible


def sync_champion(cur,user,awards=None):
    """Single shared completion per identity and finished New York week."""
    start=champion_start(cur)
    if start is None:return False
    enrollment=_enrollment(cur,user)
    earliest=enrollment["consented_at"] if enrollment else None
    if earliest:
        from datetime import timedelta
        from zoneinfo import ZoneInfo
        day=earliest.astimezone(ZoneInfo("America/New_York")).date()
        start=max(start,day+timedelta(days=7-day.weekday()))
    weeks={}
    for r in awards if awards is not None else verified_awards(cur,user,enrollment):
        if not r["finished_week"] or r["week_start"]<start:continue
        c=r["challenge_id"]
        if c.startswith("therapy:practice:") and not therapy_champion_pilot_eligible(user):continue
        counts=weeks.setdefault(r["week_start"],[0,0,0])
        if r["kind"]=="challenge":counts[0]+=1
        else:
            counts[1]+=1
            if c.endswith(("-explorer","-expert",":explorer",":expert")):counts[2]+=1
    for week,(assignments,games,advanced) in sorted(weeks.items()):
        qualified,stretch=week_qualification(assignments,games,advanced)
        if qualified:
            cur.execute("""INSERT INTO verifyd_shop_champion_weeks(identity_id,week_start,stretch,points)
                VALUES(%s,%s,%s,%s) ON CONFLICT(identity_id,week_start) DO NOTHING
                RETURNING week_start""",
                (user,week,stretch,WEEKLY_REWARD_POINTS))
            if cur.fetchone():
                # Existing bonuses stay fully credited. Only new receipts get scheduled.
                credits.schedule(cur,user,"champion",week.isoformat(),WEEKLY_REWARD_POINTS)
    return True


# PR #450 introduced a live reversible wallet alongside this disabled checkout
# draft. Never ignore an active prior reservation or count it as fulfilled.
# All callers that can change orders hold the existing per-user credits lock.
MANUAL_HOLD_STATES = ("guardian", "requested", "reviewed")
MANUAL_CHAMPION_IDS = ("ultimate-paddlezlam-pro-series-set", "spikeball-standard-kit")


def _manual_wallet_usage(cur, user):
    cur.execute("SELECT to_regclass('vf_wallet_holds') AS holds")
    if not cur.fetchone()["holds"]:
        return dict(points=0, active=0, recent=0, champions=0)
    cur.execute("""SELECT
        COALESCE(SUM(points) FILTER (WHERE state IN %s),0) AS points,
        COUNT(*) FILTER (WHERE state IN %s) AS active,
        COUNT(*) FILTER (WHERE created_at>=NOW()-INTERVAL '24 hours') AS recent,
        COUNT(*) FILTER (WHERE state IN %s AND item_id IN %s) AS champions
        FROM vf_wallet_holds WHERE owner_id=%s""",
        (MANUAL_HOLD_STATES, MANUAL_HOLD_STATES, MANUAL_HOLD_STATES,
         MANUAL_CHAMPION_IDS, user))
    return {key:int(value) for key,value in cur.fetchone().items()}


def balance(cur,user):
    _lock_user(cur,user)
    enrollment=_access(cur,user)
    awards=verified_awards(cur,user,enrollment)
    sync_champion(cur,user,awards)
    # Verify full award receipts for eligibility and week milestones. Only
    # their released installments may be reserved or spent in the Shop.
    rank={("rank",r["challenge_id"]):int(r["points"]) for r in awards}
    cur.execute("SELECT week_start,points FROM verifyd_shop_champion_weeks WHERE identity_id=%s",(user,))
    bonus={("champion",r["week_start"].isoformat()):int(r["points"]) for r in cur.fetchall()}
    pending=credits.pending(cur,user)
    rank_pending=sum(pending.get(key,0) for key in rank)
    bonus_pending=sum(pending.get(key,0) for key in bonus)
    rank_points=sum(rank.values())-rank_pending
    bonus_points=sum(bonus.values())-bonus_pending
    # Daily usage is shared. Pending totals and next date exclude sources
    # that cannot be redeemed here, including awards before K–12 consent.
    schedule=credits.summary(cur,user,eligible_keys=rank.keys() | bonus.keys())
    cur.execute("""SELECT
        COALESCE(SUM(points) FILTER (WHERE status IN ('requested','approved')),0) AS points_reserved,
        COALESCE(SUM(points) FILTER (WHERE status='fulfilled'),0) AS points_spent
        FROM verifyd_shop_requests WHERE identity_id=%s""",(user,))
    data={k:int(v) for k,v in cur.fetchone().items()}
    manual=_manual_wallet_usage(cur,user)
    return {**summarize(rank_points+bonus_points,data["points_reserved"]+manual["points"],data["points_spent"]),
            **schedule,"rank_points":rank_points,"shop_bonus_points":bonus_points,
            "rank_points_pending":rank_pending,"shop_bonus_pending":bonus_pending}


def summarize(points_earned, points_reserved, points_spent):
    used = points_reserved + points_spent
    return dict(points_earned=points_earned, points_reserved=points_reserved,
                points_spent=points_spent, points_used=used,
                points_available=max(0, points_earned-used))


def champion_goals(weeks,stretch,claims,available,enabled):
    # Each reserved/fulfilled premium set consumes one journey. Cancellation or
    # decline releases the attempt. A second set needs another 28/12 weeks.
    goal_weeks=CHAMPION_WEEKS*(claims+1)
    goal_stretch=CHAMPION_STRETCH_WEEKS*(claims+1)
    return dict(enabled=enabled, qualifying_weeks=weeks, stretch_weeks=stretch,
                claimed_sets=claims, qualifying_weeks_required=goal_weeks,
                stretch_weeks_required=goal_stretch, points_required=CHAMPION_POINTS,
                weekly_bonus=WEEKLY_REWARD_POINTS,
                unlocked=bool(enabled and weeks>=goal_weeks and stretch>=goal_stretch),
                ready=bool(enabled and weeks>=goal_weeks and stretch>=goal_stretch and available>=CHAMPION_POINTS))


def champion_progress(cur,user,available):
    # balance() has already reconciled the completed weeks in this transaction.
    start=champion_start(cur)
    cur.execute("""SELECT COUNT(*) AS weeks,COUNT(*) FILTER(WHERE stretch) AS stretch
        FROM verifyd_shop_champion_weeks WHERE identity_id=%s""",(user,))
    weeks=cur.fetchone()
    cur.execute("""SELECT COALESCE(SUM((item->>'quantity')::integer),0) AS claims
        FROM verifyd_shop_requests r CROSS JOIN LATERAL jsonb_array_elements(r.items) item
        WHERE r.identity_id=%s AND r.status IN ('requested','approved','fulfilled')
        AND item->>'sku' IN ('paddlezlam-pro-set','spikeball-standard-kit')""",(user,))
    claims=int(cur.fetchone()["claims"])+_manual_wallet_usage(cur,user)["champions"]
    return {**champion_goals(int(weeks["weeks"]),int(weeks["stretch"]),claims,
                          available,start is not None),
            "therapy_practice_pilot":bool(start is not None and therapy_champion_pilot_eligible(user))}


def _lock_user(cur, user):
    # Serialize Shop writes and protect status without blocking the foreign
    # key checks of a concurrent producer that holds the credit lock.
    cur.execute("SELECT status,email_verified FROM verifyd_identities WHERE id=%s FOR NO KEY UPDATE",(user,))
    row = cur.fetchone()
    if not row or row["status"] != "active" or row["email_verified"] is not True:
        fail(401,"session_required")
    credits.lock(cur, user)


def _enrollment(cur,user):
    cur.execute("SELECT * FROM verifyd_shop_k12_enrollment WHERE identity_id=%s",(user,))
    return cur.fetchone()


def _access(cur,user):
    # Caller holds the account row lock; all consent and request mutations use it too.
    enrollment=_enrollment(cur,user)
    if enrollment or user in _ids(K12_IDS):
        if not _minor_pilot(user) or not enrollment or not enrollment["guardian_id"] or enrollment["revoked_at"] or not enrollment["consented_at"] or enrollment["consent_version"] != K12_POLICY:
            fail(403,"guardian_consent_required")
        if not _guardian_pilot(enrollment["guardian_id"]):
            fail(403,"guardian_consent_required")
        cur.execute("SELECT status,email_verified FROM verifyd_identities WHERE id=%s",(enrollment["guardian_id"],))
        guardian=cur.fetchone()
        if not guardian or guardian["status"] != "active" or guardian["email_verified"] is not True:
            fail(403,"guardian_consent_required")
        manual_wallet._checkout_relationship(cur, user, enrollment["guardian_id"])
        return enrollment
    if not _eligible(user):
        fail(403,"rewards_shop_pilot_only")
    manual_wallet._checkout_relationship(cur, user, None)
    return None


def _grade_ok(sku,enrollment):
    if not enrollment:return True
    match=re.search(r"Grades (K|[0-9]+)–([0-9]+)",CATALOG[sku]["grades"])
    if not match:return False
    minimum=0 if match.group(1)=="K" else int(match.group(1))
    return minimum<=enrollment["grade"]<=int(match.group(2))


def private_balance(authorization):
    """Called only by the owner-only profile route; never by public rank."""
    user = _owner(authorization)
    with get_db() as conn:
        return balance(conn.cursor(), user)


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Line(Strict):
    sku: str = Field(min_length=1,max_length=50)
    quantity: int = Field(ge=1,le=3,strict=True)


class Shipping(Strict):
    recipient: str = Field(min_length=2,max_length=100)
    address1: str = Field(min_length=3,max_length=120)
    address2: str = Field(default="",max_length=120)
    city: str = Field(min_length=2,max_length=80)
    state: str = Field(pattern=r"^[A-Z]{2}$")
    postal_code: str = Field(pattern=r"^[0-9]{5}(-[0-9]{4})?$")
    country: Literal["US"] = "US"
    @field_validator("recipient","address1","address2","city","state","postal_code",mode="before")
    @classmethod
    def clean(cls,v):
        if not isinstance(v,str) or any(ord(c)<32 or ord(c)==127 for c in v):
            raise ValueError("invalid shipping field")
        return v.strip()
    @field_validator("state")
    @classmethod
    def valid_state(cls,v):
        if v not in "AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY".split():
            raise ValueError("unsupported state")
        return v


class Cart(Strict):
    request_key: uuid.UUID
    items: list[Line] = Field(min_length=1,max_length=CART_MAX)
    shipping: Shipping | None = None


class GuardianShipping(Strict):
    shipping: Shipping


def shipping_cipher():
    if not _flag(SHIPPING_FLAG):return None
    try:
        from cryptography.fernet import Fernet
        return Fernet(os.environ[SHIPPING_KEY].encode())
    except (KeyError,ValueError,ImportError):
        return None


def require_fulfillment():
    box=shipping_cipher()
    if box is None:fail(503,"shipping_unavailable")
    return box


def shipping_bytes(shipping):
    return json.dumps(shipping.model_dump(),sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()


def save_shipping(cur,rid,actor,shipping,box):
    cur.execute("""INSERT INTO verifyd_shop_shipping(request_id,sealed,submitted_by)
         VALUES(%s,%s,%s)""",(rid,box.encrypt(shipping_bytes(shipping)).decode(),actor))


def queue_alert(cur,rid):
    cur.execute("INSERT INTO verifyd_shop_alerts(request_id) VALUES(%s) ON CONFLICT DO NOTHING",(rid,))


def alert_message(rid,items):
    # Never include recipient identity, the delivery address, or any learner,
    # school, clinical, or private record in a mailbox.
    lines="\n".join(f'{i["quantity"]} x {i["name"]}' for i in items)
    return {"from":"VeriFYD <noreply@vfvid.com>","to":[ALERT_TO],
            "subject":"VeriFYD Shop: request ready for review",
            "text":f"Order reference: {rid}\n{lines}\nReview and view the protected shipping destination at https://vfvid.com/admin (VeriFYD Shop). Do not ship before approving the request."}


def deliver_alert(rid):
    # Run AFTER the order transaction is committed. Claim once; a crash or
    # uncertain provider result requires operator reconciliation, never auto-retry.
    if not enabled() or not _flag(ALERT_FLAG) or not shipping_cipher():return
    if not os.getenv("RESEND_API_KEY"):return
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("""UPDATE verifyd_shop_alerts a SET state='sending',updated_at=NOW()
            FROM verifyd_shop_requests r WHERE a.request_id=%s AND a.request_id=r.request_id
            AND a.state='pending' AND r.status IN ('requested','approved')
            AND (NOT r.k12_guardian_required OR r.guardian_approved_at IS NOT NULL)
            AND EXISTS(SELECT 1 FROM verifyd_shop_shipping s WHERE s.request_id=r.request_id)
            RETURNING r.items""",(rid,))
        row=cur.fetchone()
    if not row:return
    try:
        from emailer import _send_with_status
        result=_send_with_status(alert_message(rid,row["items"]))
        provider_id=result.get("provider_message_id") if result.get("accepted") else None
    except Exception:
        provider_id=None
    with get_db() as conn:
        conn.cursor().execute("""UPDATE verifyd_shop_alerts SET state=%s,provider_message_id=%s,updated_at=NOW()
            WHERE request_id=%s AND state='sending'""",("sent" if provider_id else "uncertain",provider_id,rid))



def normalize(items):
    lines = {}
    for item in items:
        if item.sku not in CATALOG:
            fail(422,"unknown_product")
        if item.sku in lines:
            fail(422,"duplicate_cart_product")
        lines[item.sku] = item.quantity
    if not lines or sum(lines.values()) > CART_MAX:
        fail(422,"cart_limit")
    if PREMIUM_SKUS.intersection(lines) and (len(lines)!=1 or sum(lines.values())!=1):
        fail(422,"one_champion_reward_per_request")
    return dict(sorted(lines.items()))


def fingerprint(lines,shipping=None):
    raw=json.dumps(lines,sort_keys=True,separators=(",",":")).encode()
    if shipping is None:return hashlib.sha256(raw).hexdigest()
    # Keyed digest, not a plaintext/guessable hash of a delivery address.
    key=hmac.digest(os.environ[SHIPPING_KEY].encode(),b"verifyd-shop-fingerprint-v1","sha256")
    return hmac.new(key,raw+b"\0"+shipping_bytes(shipping),"sha256").hexdigest()


def _event(cur, rid, actor, state):
    cur.execute("INSERT INTO verifyd_shop_events(event_id,request_id,actor_id,status) VALUES(%s,%s,%s,%s)",
                (str(uuid.uuid4()),rid,actor,state))


def _receipt(row):
    return {**{k:row[k] for k in ("request_id","items","points","status","created_at","updated_at")},
            "guardian_approval_required":bool(row.get("k12_guardian_required") and not row.get("guardian_approved_at"))}


@router.get("/access")
def access(response: Response, authorization: str | None = Header(None)):
    user=_owner(authorization,access_probe=True)
    response.headers["Cache-Control"]="no-store"
    if _guardian_pilot(user):return {"identity_id":user,"role":"guardian"}
    if not _eligible(user):fail(403,"rewards_shop_pilot_only")
    with get_db() as conn:
        cur=conn.cursor();_lock_user(cur,user);_access(cur,user)
        return {"identity_id":user,"role":"participant"}


@router.get("/catalog")
def catalog(response: Response, authorization: str | None = Header(None)):
    user = _owner(authorization)
    response.headers["Cache-Control"] = "no-store"
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("SELECT sku,stock,enabled,approved_image,landed_cents FROM verifyd_shop_inventory ORDER BY sku")
        rows = {r["sku"]:r for r in cur.fetchall()}
        wallet=balance(cur,user)
        champion=champion_progress(cur,user,wallet["points_available"])
        enrollment=_enrollment(cur,user)
        products = []
        for sku, d in CATALOG.items():
            if not _grade_ok(sku,enrollment):continue
            row = rows.get(sku,{})
            img = row.get("approved_image")
            products.append(dict(sku=sku,name=d["name"],category=d["category"],grades=d["grades"],description=d["description"],
                            points=d["points"],image=img,premium=sku in PREMIUM_SKUS,
                            available=bool(row.get("enabled") and row.get("stock",0)>0 and
                                           img and row.get("landed_cents") and
                                           (sku not in PREMIUM_SKUS or champion["ready"]))))
        return dict(products=products, balance=wallet, champion=champion, cart_max=CART_MAX,
                    request_only=True, fulfillment="manual_review", guardian_review_required=bool(enrollment),
                    shipping_available=shipping_cipher() is not None, shipping_country="US")


@router.get("/me")
def me(response: Response, authorization: str | None = Header(None),
       limit: int = Query(50,ge=1,le=100), offset: int = Query(0,ge=0,le=10000)):
    user = _owner(authorization)
    response.headers["Cache-Control"] = "no-store"
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""SELECT request_id,items,points,status,created_at,updated_at,k12_guardian_required,guardian_approved_at FROM verifyd_shop_requests
                       WHERE identity_id=%s ORDER BY created_at DESC,request_id LIMIT %s OFFSET %s""",
                    (user,limit,offset))
        requests = [_receipt(r) for r in cur.fetchall()]
        wallet=balance(cur,user)
        return dict(balance=wallet,champion=champion_progress(cur,user,wallet["points_available"]),requests=requests, guardian_review_required=bool(_enrollment(cur,user)))


@router.post("/requests",status_code=202)
def submit(payload: Cart, response: Response, background_tasks: BackgroundTasks, authorization: str | None = Header(None)):
    user = _owner(authorization)
    response.headers["Cache-Control"] = "no-store"
    lines = normalize(payload.items)
    box=require_fulfillment()
    key=str(payload.request_key)
    with get_db() as conn:
        cur = conn.cursor()
        # Serialize every movement of this user's points; concurrent earn operations
        # only increase them. Sorted inventory locks avoid multi-SKU deadlocks.
        _lock_user(cur,user)
        enrollment=_access(cur,user)
        if enrollment and payload.shipping is not None:fail(422,"guardian_shipping_only")
        if not enrollment and payload.shipping is None:fail(422,"shipping_required")
        fp=fingerprint(lines,payload.shipping)
        if any(not _grade_ok(sku,enrollment) for sku in lines):fail(403,"grade_unavailable")
        cur.execute("SELECT * FROM verifyd_shop_requests WHERE identity_id=%s AND idempotency_key=%s",(user,key))
        existing = cur.fetchone()
        if existing:
            if existing["fingerprint"] != fp:
                fail(409,"request_key_conflict")
            return dict(request=_receipt(existing),balance=balance(cur,user),replayed=True)
        total = sum(CATALOG[s]["points"] * q for s,q in lines.items())
        wallet=balance(cur,user)
        if PREMIUM_SKUS.intersection(lines):
            if not champion_progress(cur,user,wallet["points_available"])["unlocked"]:
                fail(409,"champion_milestone_locked")
        if total > wallet["points_available"]:
            fail(409,"insufficient_points")
        manual=_manual_wallet_usage(cur,user)
        # Until there is an approved atomic hold-to-order conversion and unified
        # role/guardian policy, do not create a second checkout while any manual
        # reservation is outstanding. Existing holds stay in place.
        if manual["active"]:
            fail(409,"manual_wallet_request_pending")
        # Rate-limit even cancelled requests; otherwise a learner could repeatedly
        # reserve/cancel, hoard inventory and generate support mail. Safe replay
        # returned above, so it does not consume a new allowance.
        checkout=manual_wallet._checkout_usage(cur,user)
        if checkout["recent"]+manual["recent"]>=3:fail(409,"daily_request_limit")
        # Limit outstanding requests, including approved, to avoid hoarding stock.
        if checkout["active"] >= 3:
            fail(409,"pending_request_limit")
        snapshots = []
        for sku,qty in lines.items():
            cur.execute("SELECT * FROM verifyd_shop_inventory WHERE sku=%s FOR UPDATE",(sku,))
            row=cur.fetchone()
            if not row or not row["enabled"] or not row["approved_image"] or not row["landed_cents"] or row["stock"]<qty:
                fail(409,"product_unavailable")
            cur.execute("UPDATE verifyd_shop_inventory SET stock=stock-%s,updated_at=NOW() WHERE sku=%s",(qty,sku))
            snapshots.append(dict(sku=sku,name=CATALOG[sku]["name"],quantity=qty,unit_points=CATALOG[sku]["points"]))
        rid=str(uuid.uuid4())
        cur.execute("""INSERT INTO verifyd_shop_requests
                       (request_id,identity_id,idempotency_key,fingerprint,items,points,k12_guardian_required)
                       VALUES(%s,%s,%s,%s,%s::jsonb,%s,%s) RETURNING *""",
                    (rid,user,key,fp,json.dumps(snapshots),total,bool(enrollment)))
        rec=cur.fetchone()
        _event(cur,rid,user,"requested")
        if not enrollment:
            save_shipping(cur,rid,user,payload.shipping,box)
            queue_alert(cur,rid)
            background_tasks.add_task(deliver_alert,rid)
        return dict(request=_receipt(rec),balance=balance(cur,user),replayed=False)


def transition(cur, rid, actor, target, owner_only):
    # Acquire owner lock before the request lock just like submit.
    cur.execute("SELECT identity_id FROM verifyd_shop_requests WHERE request_id=%s",(rid,))
    info=cur.fetchone()
    if not info or (owner_only and info["identity_id"] != actor):
        fail(404,"request_not_found")
    user=info["identity_id"]
    # Operators can decline requests from inactive accounts. Keep points and
    # inventory auditable; deleting identities with orders needs a reviewed policy.
    if owner_only:
        _lock_user(cur,user)
    else:
        cur.execute("SELECT id FROM verifyd_identities WHERE id=%s FOR NO KEY UPDATE",(user,))
        if not cur.fetchone(): fail(404,"request_not_found")
        credits.lock(cur, user)
    cur.execute("SELECT * FROM verifyd_shop_requests WHERE request_id=%s FOR UPDATE",(rid,))
    row=cur.fetchone()
    if target in {"approved","fulfilled"}:
        _lock_user(cur,user)
        _access(cur,user)
        if row["k12_guardian_required"] and not row["guardian_approved_at"]:
            fail(409,"guardian_request_approval_required")
        # Identical fulfilled replay returns its receipt even though the address
        # has been purged; no new shipment or state transition.
        if row["status"] != target:
            require_fulfillment()
            cur.execute("SELECT 1 FROM verifyd_shop_shipping WHERE request_id=%s",(rid,))
            if not cur.fetchone():fail(409,"shipping_required")
    if row["status"] == target:
        return row
    allowed={"requested":{"cancelled"} if owner_only else {"approved","declined"},
             "approved":set() if owner_only else {"fulfilled","declined"}}
    if target not in allowed.get(row["status"],set()):
        fail(409,"invalid_request_transition")
    if target in {"cancelled","declined"}:
        for item in sorted(row["items"],key=lambda x:x["sku"]):
            cur.execute("UPDATE verifyd_shop_inventory SET stock=stock+%s,updated_at=NOW() WHERE sku=%s",
                        (item["quantity"],item["sku"]))
    cur.execute("UPDATE verifyd_shop_requests SET status=%s,updated_at=NOW() WHERE request_id=%s RETURNING *",(target,rid))
    row=cur.fetchone()
    _event(cur,rid,actor,target)
    if target in {"cancelled","declined","fulfilled"}:
        cur.execute("DELETE FROM verifyd_shop_shipping WHERE request_id=%s",(rid,))
        cur.execute("UPDATE verifyd_shop_alerts SET state='cancelled',updated_at=NOW() WHERE request_id=%s AND state='pending'",(rid,))
    return row


@router.post("/requests/{rid}/cancel")
def cancel(rid: uuid.UUID, response: Response, authorization: str | None = Header(None)):
    user=_owner(authorization)
    response.headers["Cache-Control"]="no-store"
    with get_db() as conn:
        cur=conn.cursor()
        row=transition(cur,str(rid),user,"cancelled",True)
        # A legacy mixed membership can lose balance access after checkout.
        # Commit the owner's authorized cancellation without exposing totals.
        try:
            updated_balance=balance(cur,user)
        except HTTPException as exc:
            if exc.status_code != 403 or not isinstance(exc.detail,dict) or exc.detail.get("error") not in {
                    "wallet_relationship_required", "guardian_role_conflict",
                    "invalid_guardian", "guardian_consent_required"}:
                raise
            return dict(request=_receipt(row))
        return dict(request=_receipt(row),balance=updated_balance)


class Review(Strict):
    status: Literal["approved","fulfilled","declined"]


@router.get("/operator/access")
def operator_access(response: Response,authorization: str | None = Header(None)):
    actor=_owner(authorization,admin=True)
    response.headers["Cache-Control"]="no-store"
    return {"identity_id":actor,"role":"operator"}


@router.get("/operator/requests")
def operator_requests(response: Response, authorization: str | None = Header(None),
                      status: Literal["requested","approved","fulfilled","declined","cancelled"]="requested",
                      limit: int = Query(50,ge=1,le=100), offset: int = Query(0,ge=0,le=10000)):
    _owner(authorization,admin=True)
    response.headers["Cache-Control"]="no-store"
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("""SELECT r.request_id,r.items,r.points,r.status,r.created_at,r.updated_at,
                    (NOT r.k12_guardian_required OR r.guardian_approved_at IS NOT NULL) AS guardian_approved,
                    EXISTS(SELECT 1 FROM verifyd_shop_shipping s WHERE s.request_id=r.request_id) AS shipping_ready,
                    COALESCE(a.state,'not_ready') AS alert_state,
                    (SELECT COUNT(*) FROM verifyd_circle_rank_awards v WHERE v.identity_id=r.identity_id
                        AND v.created_at>=r.created_at-INTERVAL '24 hours' AND v.created_at<=r.created_at) AS recent_awards,
                    (SELECT COUNT(*) FROM verifyd_shop_requests q WHERE q.identity_id=r.identity_id
                        AND q.created_at>=r.created_at-INTERVAL '24 hours' AND q.created_at<=r.created_at) AS recent_requests
                    FROM verifyd_shop_requests r LEFT JOIN verifyd_shop_alerts a ON a.request_id=r.request_id
                    WHERE r.status=%s ORDER BY r.created_at,r.request_id LIMIT %s OFFSET %s""",
                    (status,limit,offset))
        return {"requests":[dict(r) for r in cur.fetchall()]}


@router.post("/operator/requests/{rid}/review")
def review(rid: uuid.UUID,payload: Review,response: Response,authorization: str | None = Header(None)):
    actor=_owner(authorization,admin=True)
    response.headers["Cache-Control"]="no-store"
    with get_db() as conn:
        return {"request":_receipt(transition(conn.cursor(),str(rid),actor,payload.status,False))}


@router.get("/operator/requests/{rid}/shipping")
def operator_shipping(rid: uuid.UUID,response: Response,authorization: str | None = Header(None)):
    actor=_owner(authorization,admin=True)
    response.headers["Cache-Control"]="no-store"
    box=require_fulfillment()
    with get_db() as conn:
        cur=conn.cursor()
        # Owner lock first, then read the address in the same transaction. A
        # concurrent cancellation cannot leave an already-purged address visible.
        cur.execute("SELECT identity_id FROM verifyd_shop_requests WHERE request_id=%s",(str(rid),))
        info=cur.fetchone()
        if not info:fail(404,"shipping_not_available")
        _lock_user(cur,info["identity_id"]);_access(cur,info["identity_id"])
        cur.execute("""SELECT s.sealed,r.identity_id FROM verifyd_shop_shipping s JOIN verifyd_shop_requests r USING(request_id)
            WHERE r.request_id=%s AND r.status IN ('requested','approved')
            AND (NOT r.k12_guardian_required OR r.guardian_approved_at IS NOT NULL)""",(str(rid),))
        row=cur.fetchone()
        if not row:fail(404,"shipping_not_available")
        try: shipping=Shipping.model_validate_json(box.decrypt(row["sealed"].encode()))
        except Exception:fail(503,"shipping_unavailable")
        _event(cur,str(rid),actor,"shipping_viewed")
        return {"shipping":shipping.model_dump()}


@router.post("/operator/requests/{rid}/alert")
def operator_alert(rid: uuid.UUID,response: Response,background_tasks: BackgroundTasks,authorization: str | None = Header(None)):
    _owner(authorization,admin=True)
    response.headers["Cache-Control"]="no-store"
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("SELECT state FROM verifyd_shop_alerts WHERE request_id=%s",(str(rid),))
        row=cur.fetchone()
        if not row:fail(404,"alert_not_ready")
        if row["state"]!="pending":fail(409,"alert_not_pending")
    background_tasks.add_task(deliver_alert,str(rid))
    return {"state":"pending"}


class Enrollment(Strict):
    learner_id: str = Field(min_length=1,max_length=100)
    guardian_id: str = Field(min_length=1,max_length=100)
    grade: int = Field(ge=0,le=12,strict=True)
    review_ref: uuid.UUID
    fictional_accounts_verified: Literal[True]
    guardian_relationship_reviewed: Literal[True]
    privacy_notice_reviewed: Literal[True]


class GuardianConsent(Strict):
    policy: Literal["rewards-k12-v1-test"]
    optional_program: Literal[True]


@router.post("/operator/k12/enroll",status_code=201)
def enroll(payload: Enrollment,response: Response,authorization: str | None = Header(None)):
    actor=_owner(authorization,admin=True)
    response.headers["Cache-Control"]="no-store"
    if not _minor_pilot(payload.learner_id) or not _guardian_pilot(payload.guardian_id):
        fail(403,"fictional_cohort_required")
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("SELECT pg_advisory_xact_lock(hashtext('vf:wallet:relationships'))")
        _lock_user(cur,payload.learner_id)
        _lock_user(cur,payload.guardian_id)
        manual_wallet._checkout_relationship(cur, payload.learner_id, payload.guardian_id, enrolling=True)
        if _manual_wallet_usage(cur, payload.learner_id)["active"]:
            fail(409,"manual_wallet_request_pending")
        # Do not convert an adult pilot with any previous shop activity.
        cur.execute("SELECT 1 FROM verifyd_shop_requests WHERE identity_id=%s UNION ALL SELECT 1 FROM verifyd_shop_champion_weeks WHERE identity_id=%s LIMIT 1",(payload.learner_id,payload.learner_id))
        if cur.fetchone():fail(409,"prior_shop_activity")
        cur.execute("""INSERT INTO verifyd_shop_k12_enrollment(identity_id,guardian_id,grade,review_ref,reviewed_by)
            VALUES(%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING RETURNING identity_id""",
            (payload.learner_id,payload.guardian_id,payload.grade,str(payload.review_ref),actor))
        if not cur.fetchone():fail(409,"enrollment_exists")
        return {"state":"awaiting_guardian"}


def _guardian_enrollment(cur,learner,guardian):
    _lock_user(cur,learner)
    row=_enrollment(cur,learner)
    if not row or row["guardian_id"]!=guardian:fail(404,"enrollment_not_found")
    return row


@router.get("/guardian/enrollments")
def guardian_enrollments(response: Response,authorization: str | None = Header(None)):
    guardian=_owner(authorization,guardian=True)
    response.headers["Cache-Control"]="no-store"
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("SELECT identity_id,consented_at,revoked_at FROM verifyd_shop_k12_enrollment WHERE guardian_id=%s ORDER BY reviewed_at",(guardian,))
        return {"enrollments":[{"learner_id":r["identity_id"],"state":"revoked" if r["revoked_at"] else "consented" if r["consented_at"] else "awaiting_guardian"} for r in cur.fetchall()],"policy":K12_POLICY}


@router.post("/guardian/{learner}/consent")
def guardian_consent(learner: str,payload: GuardianConsent,response: Response,authorization: str | None = Header(None)):
    guardian=_owner(authorization,guardian=True)
    response.headers["Cache-Control"]="no-store"
    with get_db() as conn:
        cur=conn.cursor();row=_guardian_enrollment(cur,learner,guardian)
        if row["revoked_at"] or not _minor_pilot(learner):fail(409,"enrollment_inactive")
        cur.execute("UPDATE verifyd_shop_k12_enrollment SET consent_version=%s,consented_at=COALESCE(consented_at,NOW()) WHERE identity_id=%s",(payload.policy,learner))
        return {"state":"consented"}


@router.get("/guardian/{learner}/requests")
def guardian_requests(learner: str,response: Response,authorization: str | None = Header(None)):
    guardian=_owner(authorization,guardian=True)
    response.headers["Cache-Control"]="no-store"
    with get_db() as conn:
        cur=conn.cursor();_guardian_enrollment(cur,learner,guardian)
        cur.execute("SELECT * FROM verifyd_shop_requests WHERE identity_id=%s AND k12_guardian_required ORDER BY created_at DESC LIMIT 100",(learner,))
        return {"requests":[_receipt(r) for r in cur.fetchall()]}


@router.post("/guardian/{learner}/requests/{rid}/approve")
def guardian_approve(learner: str,rid: uuid.UUID,payload: GuardianShipping,response: Response,background_tasks: BackgroundTasks,authorization: str | None = Header(None)):
    guardian=_owner(authorization,guardian=True)
    response.headers["Cache-Control"]="no-store"
    box=require_fulfillment()
    with get_db() as conn:
        cur=conn.cursor();_guardian_enrollment(cur,learner,guardian);_access(cur,learner)
        cur.execute("SELECT * FROM verifyd_shop_requests WHERE identity_id=%s AND request_id=%s AND k12_guardian_required FOR UPDATE",(learner,str(rid)))
        row=cur.fetchone()
        if not row:fail(404,"request_not_found")
        if row["status"]!="requested":fail(409,"invalid_request_transition")
        if not row["guardian_approved_at"]:
            cur.execute("UPDATE verifyd_shop_requests SET guardian_approved_at=NOW(),updated_at=NOW() WHERE request_id=%s RETURNING *",(str(rid),))
            row=cur.fetchone();_event(cur,str(rid),guardian,"guardian_approved")
            save_shipping(cur,str(rid),guardian,payload.shipping,box)
            queue_alert(cur,str(rid))
            background_tasks.add_task(deliver_alert,str(rid))
        else:
            # An identical retry is safe; do not silently replace delivery data.
            cur.execute("SELECT sealed FROM verifyd_shop_shipping WHERE request_id=%s",(str(rid),))
            saved=cur.fetchone()
            try: matches=bool(saved and hmac.compare_digest(box.decrypt(saved["sealed"].encode()),shipping_bytes(payload.shipping)))
            except Exception:fail(503,"shipping_unavailable")
            if not matches:
                fail(409,"shipping_already_submitted")
        return {"request":_receipt(row)}


@router.post("/guardian/{learner}/requests/{rid}/decline")
def guardian_decline(learner: str,rid: uuid.UUID,response: Response,authorization: str | None = Header(None)):
    guardian=_owner(authorization,guardian=True)
    response.headers["Cache-Control"]="no-store"
    with get_db() as conn:
        cur=conn.cursor();_guardian_enrollment(cur,learner,guardian)
        cur.execute("SELECT 1 FROM verifyd_shop_requests WHERE identity_id=%s AND request_id=%s AND k12_guardian_required",(learner,str(rid)))
        if not cur.fetchone():fail(404,"request_not_found")
        return {"request":_receipt(transition(cur,str(rid),guardian,"declined",False))}


def _release_requests(cur,learner,actor):
    # Both withdrawal routes hold the owner and credit locks. Release all
    # reservations, protected addresses and pending alerts in that transaction.
    cur.execute("SELECT request_id FROM verifyd_shop_requests WHERE identity_id=%s AND status IN ('requested','approved') ORDER BY request_id",(learner,))
    pending=cur.fetchall()
    # Lock all involved stock in SKU order before releasing any of it.
    cur.execute("""SELECT sku FROM verifyd_shop_inventory WHERE sku IN
      (SELECT item->>'sku' FROM verifyd_shop_requests r CROSS JOIN LATERAL jsonb_array_elements(r.items) item
       WHERE r.identity_id=%s AND r.status IN ('requested','approved')) ORDER BY sku FOR UPDATE""",(learner,))
    cur.fetchall()
    for row in pending:transition(cur,row["request_id"],actor,"declined",False)
    return len(pending)


def _revoke(cur,learner,actor):
    cur.execute("""UPDATE verifyd_shop_k12_enrollment SET revoked_at=COALESCE(revoked_at,NOW())
                   WHERE identity_id=%s RETURNING guardian_id""",(learner,))
    guardian=cur.fetchone()["guardian_id"]
    cur.execute("SELECT to_regclass('vf_wallet_members') AS members")
    if cur.fetchone()["members"]:
        member=manual_wallet._membership(cur, learner)
        if member and member["state"] in ("invited","student") and (
                actor == learner or member["guardian_id"] == guardian):
            manual_wallet._close_membership(cur, actor, member, "revoke")
    return {"state":"revoked","released_requests":_release_requests(cur,learner,actor)}


@router.post("/k12/opt-out")
def opt_out(response: Response,authorization: str | None = Header(None)):
    user=_owner(authorization)
    response.headers["Cache-Control"]="no-store"
    with get_db() as conn:
        cur=conn.cursor();_lock_user(cur,user)
        if not _enrollment(cur,user):fail(404,"enrollment_not_found")
        return _revoke(cur,user,user)


@router.post("/guardian/{learner}/revoke")
def guardian_revoke(learner: str,response: Response,authorization: str | None = Header(None)):
    guardian=_owner(authorization,guardian=True)
    response.headers["Cache-Control"]="no-store"
    with get_db() as conn:
        cur=conn.cursor();_guardian_enrollment(cur,learner,guardian)
        return _revoke(cur,learner,guardian)


class Inventory(Strict):
    adjustment_key: uuid.UUID
    delta: int = Field(ge=-100,le=100,strict=True)
    landed_cents: int = Field(ge=1,le=PREMIUM_LANDED_CAP,strict=True)
    premium_budget_reviewed: bool = False
    enabled: bool
    approved_image: str = Field(max_length=180)
    supplier_and_safety_reviewed: Literal[True]
    picture_rights_reviewed: Literal[True]


@router.get("/operator/catalog")
def operator_catalog(response: Response,authorization: str | None = Header(None)):
    _owner(authorization,admin=True)
    response.headers["Cache-Control"]="no-store"
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("SELECT * FROM verifyd_shop_inventory ORDER BY sku")
        return {"products":[{**dict(row),**CATALOG[row["sku"]]} for row in cur.fetchall() if row["sku"] in CATALOG]}


@router.patch("/operator/catalog/{sku}")
def inventory(sku: str,payload: Inventory,response: Response,authorization: str | None = Header(None)):
    actor=_owner(authorization,admin=True)
    response.headers["Cache-Control"]="no-store"
    if sku not in CATALOG or not IMAGE_RE.fullmatch(payload.approved_image):
        fail(422,"invalid_product_or_image")
    if sku in PREMIUM_SKUS:
        if not payload.premium_budget_reviewed:
            fail(422,"premium_budget_review_required")
    elif payload.landed_cents>999:
        fail(422,"ordinary_reward_cost_cap")
    if not _approved_image_exists(payload.approved_image):
        fail(422,"approved_image_missing")
    with get_db() as conn:
        cur=conn.cursor()
        # Stock is available stock, not the reserved quantities; adjustments
        # recorded as an audit event, after physical stock/landed-price review.
        cur.execute("SELECT stock FROM verifyd_shop_inventory WHERE sku=%s FOR UPDATE",(sku,))
        stock=cur.fetchone()["stock"]
        cur.execute("SELECT * FROM verifyd_shop_inventory_events WHERE event_id=%s",(str(payload.adjustment_key),))
        previous=cur.fetchone()
        if previous:
            expected=(sku,actor,payload.delta,payload.landed_cents,payload.enabled,payload.approved_image,payload.premium_budget_reviewed)
            actual=tuple(previous[x] for x in ("sku","actor_id","delta","landed_cents","enabled","approved_image","premium_budget_reviewed"))
            if expected != actual: fail(409,"adjustment_key_conflict")
            cur.execute("SELECT * FROM verifyd_shop_inventory WHERE sku=%s",(sku,))
            return {"product":dict(cur.fetchone()),"replayed":True}
        stock += payload.delta
        if not 0 <= stock <= 1000000:
            fail(409,"invalid_stock")
        cur.execute("""UPDATE verifyd_shop_inventory SET stock=%s,enabled=%s,landed_cents=%s,
                   approved_image=%s,updated_at=NOW() WHERE sku=%s RETURNING *""",
                    (stock,payload.enabled,payload.landed_cents,payload.approved_image,sku))
        row=cur.fetchone()
        cur.execute("""INSERT INTO verifyd_shop_inventory_events
                    (event_id,sku,actor_id,delta,landed_cents,enabled,approved_image,premium_budget_reviewed)
                    VALUES(%s,%s,%s,%s,%s,%s,%s,%s)""",
                    (str(payload.adjustment_key),sku,actor,payload.delta,payload.landed_cents,payload.enabled,payload.approved_image,payload.premium_budget_reviewed))
        return {"product":dict(row)}
