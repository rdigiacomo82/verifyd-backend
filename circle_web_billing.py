"""Circle web checkout, isolated from native billing and legacy email-based plans."""
from datetime import datetime, timezone, timedelta
from decimal import Decimal
import os
import re
import uuid
import threading
import time
import requests
from fastapi import APIRouter, Header, HTTPException, Response
from database import get_db

router = APIRouter(prefix="/circle/web-billing")
SITE = "https://vfvid.com"
API = "https://api-m.paypal.com/v1/"
PLAN = "P-41A64195GU027961KNLN2F5A"
_lock = threading.Lock()
_cached = ("", 0)
_verified_until = 0


def require(ok, status=503, reason="verification_unavailable"):
    if not ok:
        raise HTTPException(status_code=status, detail=reason)


def configured():
    return (os.getenv("PAYPAL_MODE", "").lower() == "live"
            and os.getenv("VERIFYD_CIRCLE_WEB_LIVE_PLAN") == PLAN
            and bool(os.getenv("PAYPAL_CLIENT_ID") and os.getenv("PAYPAL_SECRET"))
            and PLAN not in [os.getenv(k) for k in ("PAYPAL_PLAN_ID", "PAYPAL_PLAN_ID_PRO", "PAYPAL_PLAN_ID_ENTERPRISE")])


def remote(method, url, **kwargs):
    r = requests.request(method, url, allow_redirects=False, timeout=(3, 7), **kwargs)
    require(r.status_code in (200, 201))
    return r.json()


def actor(auth):
    token = (auth or "").removeprefix("Bearer ").strip()
    require(re.fullmatch(r"[a-zA-Z0-9._-]{40,4096}", token), 401, "sign_in_required")
    headers = {"Authorization": token}
    r = requests.post(SITE + "/hcgi/platform/api/collections/users/auth-refresh",
                      headers=headers, timeout=(3, 6), allow_redirects=False)
    require(r.status_code not in (401, 403), 401, "sign_in_required")
    require(r.status_code == 200)
    user = r.json()["record"]["id"]
    require(re.fullmatch(r"[A-Za-z0-9_-]{1,100}", user))
    linked = remote("GET", SITE + "/hcgi/api/circle/identity/status", headers=headers)
    identity = (linked.get("trust_voice_identity") or {}).get("identity_id")
    require(linked.get("linked") is True and identity, 409, "link_identity_first")
    require(not linked.get("subscription_active"), 409, "existing_subscription")
    return user, str(identity)


def money(amount, expected):
    return amount.get("currency_code") == "USD" and Decimal(amount["value"]) == Decimal(expected)


def check_plan(p):
    require(p["id"] == PLAN and p["status"] == "ACTIVE" and len(p["billing_cycles"]) == 1)
    cycle = p["billing_cycles"][0]
    require(cycle["tenure_type"] == "REGULAR" and cycle["total_cycles"] == 0
            and cycle["frequency"] == {"interval_unit": "MONTH", "interval_count": 1}
            and money(cycle["pricing_scheme"]["fixed_price"], "4.99")
            and money(p["payment_preferences"]["setup_fee"], "0") and not p.get("taxes"))


def merchant():
    global _cached, _verified_until
    require(configured())
    with _lock:
        if not _cached[0] or time.monotonic() >= _cached[1]:
            data = remote("POST", API + "oauth2/token", auth=(os.environ["PAYPAL_CLIENT_ID"],
                          os.environ["PAYPAL_SECRET"]), data={"grant_type": "client_credentials"})
            _cached = (data["access_token"], time.monotonic() + min(300, int(data["expires_in"]) - 30))
        headers = {"Authorization": "Bearer " + _cached[0]}
        if not _verified_until or time.monotonic() >= _verified_until:
            check_plan(remote("GET", API + "billing/plans/" + PLAN, headers=headers))
            _verified_until = time.monotonic() + 120
    return headers


def schema():
    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute("""CREATE TABLE IF NOT EXISTS circle_web_purchases (
                account_id text PRIMARY KEY, identity_id text UNIQUE NOT NULL,
                reference uuid UNIQUE NOT NULL, subscription_id text UNIQUE,
                created_at timestamptz NOT NULL DEFAULT now())""")


def reserve(user, identity, create):
    with get_db() as conn:
        with conn.cursor() as cur:
            if create:
                cur.execute("""INSERT INTO circle_web_purchases(account_id,identity_id,reference)
                    VALUES (%s,%s,%s) ON CONFLICT DO NOTHING""", (user,identity,str(uuid.uuid4())))
            cur.execute("""SELECT * FROM circle_web_purchases WHERE account_id=%s OR identity_id=%s""",
                        (user,identity))
            rows = cur.fetchall()
            require(not rows or (len(rows)==1 and rows[0]["account_id"] == user and
                    rows[0]["identity_id"] == identity),409,"account_link_changed")
            return rows[0] if rows else None


def approval(sub):
    sid = sub["id"]
    require(re.fullmatch(r"I-[A-Z0-9]{5,32}", sid))
    url = next((l["href"] for l in sub.get("links", []) if l.get("rel") == "approve"), None)
    if url:
        require(re.fullmatch(r"https://www\.paypal\.com/(?:webapps/billing/subscriptions(?:/approve)?|subscriptions/approve)\?ba_token=[a-zA-Z0-9_-]+", url))
    return url


def start(row, headers):
    ref = str(row["reference"])
    # Reuse the durable reservation and PayPal idempotency key, including after a network timeout.
    require(datetime.now(timezone.utc)-row["created_at"] < timedelta(hours=1),409,"check_previous_checkout")
    sub = remote("POST", API+"billing/subscriptions",headers={**headers,"PayPal-Request-Id":ref},
                 json={"plan_id":PLAN, "custom_id":ref,
                       "application_context":{"shipping_preference":"NO_SHIPPING","user_action":"SUBSCRIBE_NOW",
                       "return_url":SITE+"/circle?checkout=return","cancel_url":SITE+"/circle?checkout=cancel"}})
    require(sub.get("status")=="APPROVAL_PENDING" and approval(sub))
    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute("""UPDATE circle_web_purchases SET subscription_id=%s
                WHERE reference=%s AND (subscription_id IS NULL OR subscription_id=%s)""",
                        (sub["id"],ref,sub["id"]))
            require(cur.rowcount==1)
    return sub


def verified_status(sub, row, now):
    require(sub["id"] == row["subscription_id"] and sub["plan_id"] == PLAN
            and sub.get("custom_id") == str(row["reference"]) and not sub.get("plan_overridden")
            and str(sub.get("quantity","1"))=="1")
    state = sub["status"]
    if state not in ("ACTIVE","CANCELLED"):
        return state.lower() if state in ("APPROVAL_PENDING","APPROVED","SUSPENDED","EXPIRED") else "unknown"
    info = sub.get("billing_info") or {}
    paid = info.get("last_payment") or {}
    if not paid or not money(paid["amount"], "4.99"):
        return "pending_payment" if state=="ACTIVE" else "cancelled"
    last = datetime.fromisoformat(paid["time"].replace("Z","+00:00"))
    import calendar
    year,month = last.year + last.month//12,last.month%12+1
    end = last.replace(year=year,month=month,day=min(last.day,calendar.monthrange(year,month)[1]))
    if info.get("next_billing_time"):
        end = min(end,datetime.fromisoformat(info["next_billing_time"].replace("Z","+00:00")))
    if last <= now < end:
        return "active" if state=="ACTIVE" else "cancelled_paid"
    return "cancelled" if state=="CANCELLED" else "pending_payment"


def resolve(auth, create):
    user, identity = actor(auth)
    headers = merchant()
    schema()
    row = reserve(user,identity,create)
    result = {"activated":False,"verification_enabled":True,"configured":True,"status":"none",
              "entitlement_source":"server","can_checkout":not row}
    if not row:
        return result
    sid = row["subscription_id"]
    if not sid:
        if not create:
            return dict(result,can_checkout=True,status="pending")
        sub = start(row,headers)
        return dict(result,status="approval_pending",approval_url=approval(sub))
    require(re.fullmatch(r"I-[A-Z0-9]{5,32}",sid))
    sub = remote("GET",API+"billing/subscriptions/"+sid,headers=headers)
    state = verified_status(sub,row,datetime.now(timezone.utc))
    result.update(status=state,activated=state in ("active","cancelled_paid"),
                  can_checkout=state in ("approval_pending","cancelled","expired"))
    if create and state=="approval_pending":
        url = approval(sub)
        require(url,409,"check_previous_checkout")
        result["approval_url"]=url
    elif create and state in ("cancelled","expired"):
        with get_db() as conn:
            with conn.cursor() as cur:
                cur.execute("""UPDATE circle_web_purchases SET reference=%s,subscription_id=NULL,
                            created_at=now() WHERE subscription_id=%s RETURNING *""",(str(uuid.uuid4()),sid))
                renewed=cur.fetchone()
                require(renewed,409,"check_previous_checkout")
        return dict(result,can_checkout=False,status="approval_pending",approval_url=approval(start(renewed,headers)))
    return result


def handle(response, auth, create):
    response.headers["Cache-Control"]="no-store"
    try:
        return resolve(auth,create)
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(503,"verification_unavailable") from None


@router.get("/status")
def status(response: Response, authorization: str = Header(default="")):
    return handle(response,authorization,False)


@router.post("/create")
def create(response: Response, authorization: str = Header(default="")):
    return handle(response,authorization,True)
