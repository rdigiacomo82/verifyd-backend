"""Isolated CI integration. Uses a throwaway PostgreSQL socket and the real Apple SDK.
Apple never sees these fixtures. Only decoded results from Apple are simulated.
"""
import os
import sys
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace as Obj
from datetime import datetime, timedelta, timezone
from unittest.mock import patch
import psycopg2
from psycopg2.extras import RealDictCursor
from fastapi import HTTPException

if __name__ != "__main__" or os.getenv("CIRCLE_TEMP_PG") != "1":
    raise SystemExit("This test requires the private, temporary CI cluster.")
socket = Path(os.environ["PGHOST"]).resolve()
assert socket.is_dir() and (socket / "PG_VERSION").exists() and socket.name.startswith("circle-iap.")
assert not os.environ.get("DATABASE_URL")

@contextmanager
def database():
    conn = psycopg2.connect(dbname="postgres", host=str(socket), cursor_factory=RealDictCursor)
    try:
        with conn:
            yield conn
    finally:
        conn.close()

sys.modules["database"] = Obj(get_db=database)
sys.modules["trust_voice_messages"] = Obj(_identity_from_bearer=lambda t:dict(id=t,status="active"))
import trust_voice_circle_apple_iap as iap
import circle_apple_reconcile as worker

def flags(**opts):
    for name, value in opts.items():
        os.environ["VERIFYD_CIRCLE_APPLE_"+name] = value

def rows(sql):
    with database() as conn:
        cur=conn.cursor()
        cur.execute(sql)
        return cur.fetchall() if cur.description else []

def check(expected, fn, *args):
    try:
        fn(*args)
    except HTTPException as exc:
        assert exc.status_code == expected, exc.status_code
    else:
        raise AssertionError("Expected rejection")

flags(IAP_ENABLED="0", REVIEW_SANDBOX_ENABLED="1", IAP_NOTIFICATIONS_ENABLED="1",
      ROOT_CERT_PATHS="certificates/AppleRootCA-G3.pem", IAP_SANDBOX_ACCOUNT_IDS="a,b")
assert iap.config("a")["verification_ready"]
assert not iap.config("other")["verification_ready"]
claim = iap.TransactionClaim(transaction_jws="fixture"*12)
payload = iap.NotificationRequest(signedPayload="fixture"*12)
check(400, iap.verify, claim, "a")
check(400, iap.signed_notification, payload)
flags(IAP_ENABLED="1")
assert iap.config("other")["verification_ready"]
assert len(iap._verification_environments()) == 2
check(400, iap.verify, claim, "a")
flags(IAP_ENABLED="0")
print("CIRCLE_PG real SDK Sandbox and Production initialization, bad signatures rejected")
iap._schema()
rows("CREATE TABLE verifyd_identities (id TEXT PRIMARY KEY, status TEXT)")
rows("INSERT INTO verifyd_identities VALUES ('a','active'), ('b','active')")
now = datetime.now(timezone.utc).replace(microsecond=0)
def transaction(num, days, original="100"):
    return dict(environment="Sandbox",original=original, transaction_id=str(num),
                expires=now+timedelta(days=days),revoked=False,ownership="PURCHASED")
tx = transaction(100, 1)
with patch.object(iap, "_verify_signed_transaction", return_value=tx):
    assert not iap.status("a")["entitlement_active"]
    for attempt in ("purchase","restore","restore again"):
        assert iap.verify(claim,"a")["entitlement_active"]
    assert len(rows("SELECT * FROM circle_apple_subscription_transactions")) == 1
    check(409, iap.verify, claim, "b")
    assert not iap.status("b")["entitlement_active"]
    flags(IAP_ENABLED="1", IAP_SANDBOX_ACCOUNT_IDS="")
    assert not iap.status("a")["entitlement_active"]
    check(403, iap.verify, claim, "a")
    flags(IAP_ENABLED="0", IAP_SANDBOX_ACCOUNT_IDS="a,b")
print("CIRCLE_PG purchase, idempotent restores, account and environment isolation passed")

def event(tx, name, stamp):
    data=Obj(signedTransactionInfo="fixture",signedRenewalInfo=None)
    note=Obj(notificationUUID=name+str(stamp), signedDate=stamp, data=data)
    with patch.object(iap, "_decode_notification", return_value=(note,"Sandbox",name)), \
         patch.object(iap, "_verify_signed_transaction", return_value=tx):
        return iap.signed_notification(payload)

renewal = transaction(101, 2)
assert not event(renewal,"DID_RENEW",100)["duplicate"]
assert event(renewal,"DID_RENEW",100)["duplicate"]
assert iap.status("a")["expires_at"] == renewal["expires"].isoformat()
event(renewal, "REFUND", 300)
assert not iap.status("a")["entitlement_active"]
with patch.object(iap,"_verify_signed_transaction",return_value=renewal):
    check(403, iap.verify, claim,"a")
event(renewal,"REFUND_REVERSED",250)
assert not iap.status("a")["entitlement_active"]
event(renewal,"REFUND_REVERSED",400)
event(renewal,"REFUND",290)
assert iap.status("a")["entitlement_active"]
assert list(worker._owners(iap,"Sandbox")) == [("100","a")]
assert not worker._apply(iap,"a",renewal)
third=transaction(102,3)
assert worker._apply(iap,"a",third)
assert iap.status("a")["expires_at"] == third["expires"].isoformat()
print("CIRCLE_PG renewal, deduplication, refund, reversal, stale event, worker passed")

race=transaction(201, 1,"201")
def compete(owner):
    try:
        return 200 if iap.verify(claim,owner)["entitlement_active"] else 0
    except HTTPException as exc:
        return exc.status_code
with patch.object(iap,"_verify_signed_transaction",return_value=race):
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(compete,["a","b"])) == [200,409]
assert len(rows("SELECT * FROM circle_apple_subscription_owners WHERE original_transaction_id='201'"))==1
early=transaction(301,1,"301")
event(early, "REFUND", 500)
with patch.object(iap,"_verify_signed_transaction",return_value=early):
    check(403, iap.verify,claim,"b")
assert not rows("SELECT * FROM circle_apple_subscription_owners WHERE original_transaction_id='301'")
print("CIRCLE_PG competing account race and refund before claim passed. No Apple purchase attempted.")
import circle_apple_schedule as jobs
assert jobs._reserve(iap,"test:Sandbox:one",True)
assert not jobs._reserve(iap,"test:Sandbox:one",True)
with ThreadPoolExecutor(max_workers=2) as pool:
    assert sorted(pool.map(lambda _: jobs._reserve(iap,"reconcile:Sandbox:check",False),[1,2])) == [False,True]
print("CIRCLE_PG one-shot and concurrent hourly job reservation passed")
