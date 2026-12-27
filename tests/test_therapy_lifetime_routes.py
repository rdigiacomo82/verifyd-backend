"""Isolated Therapy billing route tests. No live endpoints or real identities.

Local mode models DB cursor results; CI runs the same scenarios on a disposable
PostgreSQL service to also exercise the actual SQL and transaction semantics.
"""
import contextlib
import hashlib
import hmac
import importlib.util
import os
import sys
import tempfile
import types
import unittest
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException, Response

PATH=Path(__file__).resolve().with_name("trust_voice_therapy_lifetime.py")
if not PATH.exists(): PATH=Path(__file__).resolve().parents[1]/"trust_voice_therapy_lifetime.py"

def account(identity): return hmac.new(b"offline-fixture-key-only",identity.encode(),hashlib.sha256).hexdigest()
def hash_token(token): return hashlib.sha256(token.encode()).hexdigest()
def unavailable(*args,**kwargs): raise AssertionError("Unexpected network call")

# Isolate imports at load only, and restore original modules afterwards.
with patch.dict(sys.modules, {
    "database":types.SimpleNamespace(get_db=unavailable),
    "trust_voice_therapy_google_iap":types.SimpleNamespace(
        PACKAGE="com.verifyd.therapy", PUBLISHER_ROOT="https://offline.invalid",
        _identity=lambda auth:{"id":auth},_obfuscated_id=account,_account_hmac_key=lambda:(os.getenv("VERIFYD_THERAPY_GOOGLE_ACCOUNT_ID_HMAC_SECRET") or os.getenv("VERIFYD_CIRCLE_GOOGLE_ACCOUNT_ID_HMAC_SECRET","")).encode(),
        _service_file=lambda:(os.getenv("VERIFYD_THERAPY_GOOGLE_SERVICE_ACCOUNT_FILE") or os.getenv("VERIFYD_CIRCLE_GOOGLE_SERVICE_ACCOUNT_FILE","")).strip(),
        _play_call=unavailable,_token_hash=hash_token,_flag=lambda name:os.getenv(name)=="1"
    ),
    "requests":types.SimpleNamespace(post=unavailable,RequestException=RuntimeError)
}):
    spec=importlib.util.spec_from_file_location("therapy_lifetime_under_test",PATH)
    app=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)

class MemoryDB:
    def __init__(self):
        self.now=datetime(2026,12,24,12,tzinfo=timezone.utc)
        self.trials={}; self.owners={}; self.legacy={}
    @contextlib.contextmanager
    def connect(self): yield self
    def cursor(self): return Cursor(self)
    def age(self,identity,hours): self.trials[identity]=self.now-timedelta(hours=hours)
    def grant(self,identity): self.legacy[identity]=True

class Cursor:
    def __init__(self,db): self.db=db; self.row=None
    def execute(self,sql,params=()):
        q=" ".join(sql.split()); db=self.db
        self.row=None
        if q.startswith("CREATE TABLE IF NOT EXISTS"): return
        if q.startswith("SELECT 1 FROM therapy_lifetime_legacy"): self.row={"exists":1} if params[0] in db.legacy else None
        elif q.startswith("SELECT started_at + INTERVAL '2160 hours'"):
            start=db.trials.get(params[0]); expires=start+timedelta(hours=2160) if start else None
            self.row={"expires":expires,"active":expires>db.now} if expires else None
        elif q.startswith("INSERT INTO therapy_lifetime_trials"): db.trials.setdefault(params[0],db.now)
        elif q.startswith("INSERT INTO therapy_lifetime_play_owners"): db.owners.setdefault(params[0],params[1])
        elif q.startswith("SELECT identity_id FROM therapy_lifetime_play_owners"): self.row={"identity_id":db.owners[params[0]]}
        else: raise AssertionError("Unexpected SQL: "+q)
    def fetchone(self): return self.row

class PostgresDB:
    def __init__(self):
        import psycopg2, psycopg2.extras
        self.driver=psycopg2
        self.cursor_factory=psycopg2.extras.RealDictCursor
        self.dsn=os.environ["THERAPY_TEST_POSTGRES_DSN"]
        if self.dsn!="postgresql://therapy_fixture:fixture_only@127.0.0.1:55432/therapy_lifetime_test":
            raise RuntimeError("Refusing any database except the dedicated loopback CI fixture")
        self.schema="therapy_qa_"+uuid.uuid4().hex
        conn=self.driver.connect(self.dsn)
        try:
            with conn: conn.cursor().execute("CREATE SCHEMA "+self.schema)
        finally: conn.close()
        app.get_db=self.connect
        app._schema()
    @contextlib.contextmanager
    def connect(self):
        conn=self.driver.connect(self.dsn,options="-c search_path="+self.schema,cursor_factory=self.cursor_factory)
        try:
            with conn: yield conn
        finally: conn.close()
    def age(self,identity,hours):
        with self.connect() as conn:
            conn.cursor().execute("UPDATE therapy_lifetime_trials SET started_at=NOW()-%s*INTERVAL '1 hour' WHERE identity_id=%s",(hours,identity))
    def grant(self,identity):
        with self.connect() as conn:
            conn.cursor().execute("INSERT INTO therapy_lifetime_legacy(identity_id,evidence_ref) VALUES (%s,%s)",(identity,"synthetic-offline-evidence"))

class RouteTest(unittest.TestCase):
    def setUp(self):
        self.db=PostgresDB() if os.getenv("THERAPY_TEST_POSTGRES_DSN") else MemoryDB()
        self.calls=[]; app.get_db=self.db.connect
        self.temp=tempfile.NamedTemporaryFile()
        self.addCleanup(self.temp.close)
        env={
            "VERIFYD_THERAPY_LIFETIME_ENABLED":"1","VERIFYD_THERAPY_LIFETIME_LEGACY_MIGRATION_READY":"0",
            "VERIFYD_THERAPY_LIFETIME_PUBLIC":"0","VERIFYD_THERAPY_LIFETIME_TEST_IDS":"test-a,test-b",
            "VERIFYD_THERAPY_GOOGLE_SERVICE_ACCOUNT_FILE":self.temp.name,
            "VERIFYD_THERAPY_GOOGLE_ACCOUNT_ID_HMAC_SECRET":"fake-local-fixture-not-a-real-key!"}
        self.enterContext(patch.dict(os.environ,env,clear=True))
        self.purchase={"purchaseState":0,"consumptionState":0,"productId":app.PRODUCT,"quantity":1,
                       "obfuscatedExternalAccountId":account("test-a"),"acknowledgementState":0,"purchaseType":0}
        self.claim=app.Claim(purchase_token="synthetic-test-token-0000000")
        self.ack_success=True
        app._play_call=self.play
    def play(self,method,url,payload=None):
        self.assertTrue(url.startswith("https://offline.invalid/com.verifyd.therapy/purchases/products/verifyd_therapy_lifetime/tokens/"))
        self.calls.append(method)
        if method=="POST":
            self.assertTrue(url.endswith(":acknowledge"))
            if self.ack_success:self.purchase["acknowledgementState"]=1
            return {}
        self.assertEqual(method,"GET")
        return dict(self.purchase)

    @contextlib.contextmanager
    def checkout_window(self):
        actor={"id":"test-a","email_lower":"owner@example.invalid","email_verified":True,"status":"active"}
        env={"VERIFYD_THERAPY_LIFETIME_TEST_IDS":"",
             "VERIFYD_THERAPY_LIFETIME_TEST_OWNER_SHA256":hashlib.sha256(actor["email_lower"].encode()).hexdigest(),
             "VERIFYD_THERAPY_LIFETIME_TRIAL_SIGNUPS":"1",
             "VERIFYD_THERAPY_LIFETIME_OWNER_CHECKOUT_START":"1800000000"}
        with patch.dict(os.environ,env), patch.object(app,"_identity",return_value=actor), patch.object(app,"datetime") as clock:
            clock.now.return_value=datetime.fromtimestamp(1800000000,timezone.utc)
            yield actor,clock

    def test_owner_window_preserves_start_and_exact_expiry(self):
        with self.checkout_window() as (_,clock):
            clock.now.return_value=datetime.fromtimestamp(1799999999,timezone.utc)
            before=app.start("fixture")
            self.assertEqual(before["state"],"trial")
            for second in (0,899):
                clock.now.return_value=datetime.fromtimestamp(1800000000+second,timezone.utc)
                status=app.status("fixture")
                self.assertEqual(status["state"],"expired")
                self.assertIn("Test card",status["notice"])
                self.assertEqual(app.start("fixture")["state"],"expired")
            clock.now.return_value=datetime.fromtimestamp(1800000900,timezone.utc)
            self.assertEqual(app.start("fixture"),before)
            self.assertEqual(app.status("fixture")["expires_at"],before["expires_at"])
            self.assertEqual(self.calls,[])

    def test_owner_window_never_starts_or_overrides_legacy(self):
        with self.checkout_window() as (_,clock):
            self.assertEqual(app.start("fixture")["state"],"expired")
            for invalid in ("","0","invalid","1800000000.0","18000000000"):
                with patch.dict(os.environ,{"VERIFYD_THERAPY_LIFETIME_OWNER_CHECKOUT_START":invalid}):
                    self.assertEqual(app.status("fixture")["state"],"not_started")
            self.db.grant("test-a")
            self.assertTrue(app.status("fixture")["legacy"])
            self.assertEqual(app.start("fixture")["state"],"permanent")

    def test_owner_window_excludes_other_users_public_and_other_testers(self):
        with self.checkout_window() as (actor,_):
            for flag in ({"VERIFYD_THERAPY_LIFETIME_PUBLIC":"1","VERIFYD_THERAPY_LIFETIME_LEGACY_MIGRATION_READY":"1"},
                         {"VERIFYD_THERAPY_LIFETIME_TEST_IDS":"test-a"},
                         {"VERIFYD_THERAPY_LIFETIME_TRIAL_SIGNUPS":"0"}):
                with patch.dict(os.environ,flag):
                    self.assertEqual(app.status("fixture")["state"],"not_started")
            actor.update(email_lower="someone@example.invalid",id="other")
            self.assertTrue(app.status("fixture")["trial_only"])
            self.assertEqual(app.start("fixture")["state"],"trial")
            actor["email_verified"]=False
            with self.assertRaises(HTTPException): app.status("fixture")
            self.assertEqual(self.calls,[])

    def test_owner_window_only_accepts_verified_play_test_receipts(self):
        with self.checkout_window():
            for kind in (None,1,False,"0"):
                if kind is None: self.purchase.pop("purchaseType",None)
                else: self.purchase["purchaseType"]=kind
                with self.assertRaises(HTTPException): app.verify(self.claim,"fixture")
            self.assertNotIn("POST",self.calls)
            self.purchase["purchaseType"]=0
            self.calls.clear()
            with self.assertLogs("therapy_lifetime_under_test",level="INFO") as logs:
                self.assertEqual(app.verify(self.claim,"fixture")["state"],"permanent")
                self.assertEqual(app.verify(self.claim,"fixture")["state"],"permanent")
            self.assertEqual(self.calls,["GET","POST","GET","GET"])
            self.assertIn("ACKNOWLEDGED",logs.output[0])
            self.assertIn("REVERIFIED",logs.output[1])
            self.assertNotIn(self.claim.purchase_token,str(logs.output))
            self.purchase["purchaseState"]=1
            with self.assertRaises(HTTPException): app.verify(self.claim,"fixture")

    def test_owner_window_checks_purchase_type_after_ack(self):
        with self.checkout_window():
            def altered(method,url,payload=None):
                result=self.play(method,url,payload)
                if method=="GET" and result["acknowledgementState"]==1: result.pop("purchaseType")
                return result
            with patch.object(app,"_play_call",side_effect=altered),self.assertRaises(HTTPException):
                app.verify(self.claim,"fixture")

    def test_explicit_ordinary_verified_trial_and_legacy_protection(self):
        env={"VERIFYD_THERAPY_LIFETIME_TRIAL_SIGNUPS":"1"}
        with patch.dict(os.environ,env), patch.object(app,"_identity",lambda token:{
            "id":token,"status":"active","email_verified":True,"email_lower":"fixture@example.invalid"}):
            self.assertEqual(app.readiness(Response())["state"],"trial_signups")
            before=app.status("trial-account")
            self.assertTrue(before["trial_only"] and before["can_start_trial"])
            self.assertEqual(before["state"],"not_started")
            self.assertEqual(app.status("trial-account")["state"],"not_started")
            expiry=app.start("trial-account")["expires_at"]
            self.assertEqual(app.start("trial-account")["expires_at"],expiry)
            self.assertEqual(app.status("trial-account")["state"],"trial")
            self.db.age("trial-account",2160)
            self.assertEqual(app.status("trial-account")["state"],"unavailable")
            self.assertFalse(app.start("trial-account")["can_start_trial"])
            with self.assertRaises(HTTPException) as err:
                app.verify(self.claim,"trial-account")
            self.assertEqual(err.exception.status_code,403)
            self.assertFalse(self.calls)
            self.db.grant("legacy")
            self.assertEqual(app.start("legacy")["state"],"permanent")
            self.assertEqual(app.status("legacy")["legacy"],True)

    def test_trial_expiration_and_repeated_start(self):
        self.assertEqual(app.status("test-a")["state"],"not_started")
        self.assertEqual(app.start("test-a")["state"],"trial")
        self.assertEqual(app.status("test-b")["state"],"not_started")
        self.db.age("test-a",2159)
        earlier=app.status("test-a")
        self.assertEqual(earlier["state"],"trial")
        self.assertEqual(app.start("test-a")["expires_at"],earlier["expires_at"])
        self.db.age("test-a",2160)
        ended=app.status("test-a")
        self.assertEqual(ended["state"],"expired")
        self.assertEqual(app.start("test-a"),{"state":"expired","expires_at":ended["expires_at"]})
        self.assertEqual(self.calls,[])
    def test_paid_legacy_grant_never_starts_trial(self):
        self.db.grant("test-a")
        self.assertEqual(app.status("test-a")["state"],"permanent")
        self.assertEqual(app.start("test-a"),{"state":"permanent","legacy":True})
        self.assertEqual(self.calls,[])
    def test_disabled_gate_and_non_allowlisted_account(self):
        with patch.dict(os.environ,{"VERIFYD_THERAPY_LIFETIME_ENABLED":"0"}):
            with self.assertRaises(HTTPException) as err: app.status("test-a")
            self.assertEqual(err.exception.status_code,503)
        # Dedicated testers can test without claiming that legacy migration is finished.
        self.assertEqual(app.readiness(Response()), {"state":"test_only"})
        self.assertEqual(app.status("test-a")["state"],"not_started")
        with patch.dict(os.environ,{"VERIFYD_THERAPY_LIFETIME_PUBLIC":"1"}):
            self.assertEqual(app.readiness(Response()), {"state":"closed"})
            with self.assertRaises(HTTPException) as err: app.start("test-a")
            self.assertEqual(err.exception.status_code,503)
        with self.assertRaises(HTTPException) as err: app.status("unapproved-test")
        self.assertEqual(err.exception.status_code,403)
    def test_readiness_fails_closed_without_dedicated_configuration(self):
        for updates in [
            {"VERIFYD_THERAPY_GOOGLE_SERVICE_ACCOUNT_FILE":""},
            {"VERIFYD_THERAPY_GOOGLE_ACCOUNT_ID_HMAC_SECRET":""},
            {"VERIFYD_CIRCLE_GOOGLE_SERVICE_ACCOUNT_FILE":self.temp.name},
            {"VERIFYD_CIRCLE_GOOGLE_ACCOUNT_ID_HMAC_SECRET":os.environ["VERIFYD_THERAPY_GOOGLE_ACCOUNT_ID_HMAC_SECRET"]},
            {"VERIFYD_THERAPY_LIFETIME_TEST_IDS":""},
        ]:
            with patch.dict(os.environ,updates):
                response=Response()
                self.assertEqual(app.readiness(response),{"state":"closed"})
                self.assertEqual(response.headers["Cache-Control"],"no-store")
                with self.assertRaises(HTTPException) as err: app.status("test-a")
                self.assertEqual(err.exception.status_code,503)
        self.assertEqual(self.calls,[])
    def test_explicit_shared_credentials_and_catalog_preflight(self):
        env={"VERIFYD_THERAPY_LIFETIME_SHARE_CIRCLE_PUBLISHER":"1",
             "VERIFYD_THERAPY_GOOGLE_SERVICE_ACCOUNT_FILE":"",
             "VERIFYD_THERAPY_GOOGLE_ACCOUNT_ID_HMAC_SECRET":"",
             "VERIFYD_CIRCLE_GOOGLE_SERVICE_ACCOUNT_FILE":self.temp.name,
             "VERIFYD_CIRCLE_GOOGLE_ACCOUNT_ID_HMAC_SECRET":"circle-offline-fixture-key-not-real",
             "VERIFYD_THERAPY_LIFETIME_CATALOG_PREFLIGHT":"1",
             "VERIFYD_THERAPY_LIFETIME_ENABLED":"0"}
        fixture={"packageName":"com.verifyd.therapy","productId":app.PRODUCT,
                 "purchaseOptions":[{"purchaseOptionId":"lifetime-access","state":"ACTIVE",
                  "buyOption":{"legacyCompatible":True},
                  "regionalPricingAndAvailabilityConfigs":[{"regionCode":"US","availability":"AVAILABLE",
                   "price":{"currencyCode":"USD","units":"4","nanos":990000000}}]}]}
        with patch.dict(os.environ,env):
            self.assertTrue(app._credentials_configured())
            self.assertEqual(app.readiness(Response()),{"state":"closed"})
            def catalog(method,url):
                self.assertEqual(method,"GET")
                self.assertEqual(url,"https://offline.invalid/com.verifyd.therapy/oneTimeProducts/verifyd_therapy_lifetime")
                return fixture
            with patch.object(app,"_play_call",catalog):
                with self.assertLogs("therapy_lifetime_under_test",level="WARNING") as logs:
                    app.startup_catalog_preflight()
                self.assertIn("RESULT=PASS",logs.output[0])
                fixture["purchaseOptions"][0]["regionalPricingAndAvailabilityConfigs"][0]["price"]["nanos"]=0
                with self.assertLogs("therapy_lifetime_under_test",level="WARNING") as logs:
                    app.startup_catalog_preflight()
                self.assertIn("CATALOG_MISMATCH",logs.output[0])
            with patch.dict(os.environ,{"VERIFYD_THERAPY_LIFETIME_SHARE_CIRCLE_PUBLISHER":"0"}):
                self.assertFalse(app._credentials_configured())
        self.assertEqual(self.calls,[])
    def test_public_mode_requires_legacy_migration_and_rejects_test_receipts(self):
        with patch.dict(os.environ,{"VERIFYD_THERAPY_LIFETIME_PUBLIC":"1",
                                    "VERIFYD_THERAPY_LIFETIME_LEGACY_MIGRATION_READY":"1"}):
            self.assertEqual(app.readiness(Response()),{"state":"public_configured"})
            self.assertEqual(app.status("other")["state"],"not_started")
            self.purchase["obfuscatedExternalAccountId"]=account("other")
            with self.assertRaises(HTTPException) as err: app.verify(self.claim,"other")
            self.assertEqual(err.exception.status_code,403)
            self.assertNotIn("POST",self.calls)
    def test_purchase_acknowledgement_and_repeated_restore(self):
        self.assertEqual(app.verify(self.claim,"test-a"),{"state":"permanent"})
        self.assertEqual(self.calls,["GET","POST","GET"])
        self.calls.clear()
        self.assertEqual(app.verify(self.claim,"test-a"),{"state":"permanent"})
        self.assertEqual(self.calls,["GET"])
    def test_acknowledgement_failure_does_not_unlock(self):
        self.ack_success=False
        with self.assertRaises(HTTPException) as err: app.verify(self.claim,"test-a")
        self.assertEqual(err.exception.status_code,503)
    def test_pending_cancelled_and_consumed_rejected(self):
        for field,value in [("purchaseState",2),("purchaseState",1),("consumptionState",1),("quantity",2),("productId","wrong")]:
            previous=self.purchase[field]
            self.purchase[field]=value
            with self.assertRaises(HTTPException) as err: app.verify(self.claim,"test-a")
            self.assertEqual(err.exception.status_code,403)
            self.purchase[field]=previous
        self.assertNotIn("POST",self.calls)
    def test_account_mismatch_and_duplicate_token(self):
        with self.assertRaises(HTTPException) as err: app.verify(self.claim,"test-b")
        self.assertEqual(err.exception.status_code,403)
        app.verify(self.claim,"test-a")
        # Even if a later upstream fixture reports another account, ownership
        # prevents reassignment of the same token.
        self.purchase["obfuscatedExternalAccountId"]=account("test-b")
        with self.assertRaises(HTTPException) as err: app.verify(self.claim,"test-b")
        self.assertEqual(err.exception.status_code,403)
    def test_refund_after_purchase_rejects_fresh_restore(self):
        app.verify(self.claim,"test-a")
        self.purchase["purchaseState"]=1
        with self.assertRaises(HTTPException) as err: app.verify(self.claim,"test-a")
        self.assertEqual(err.exception.status_code,403)
    def test_apple_clock_disabled_independently_and_no_cache(self):
        with self.assertRaises(HTTPException) as err: app.apple_clock(Response())
        self.assertEqual(err.exception.status_code,503)
        with patch.dict(os.environ,{"VERIFYD_THERAPY_LIFETIME_APPLE_ENABLED":"1"}):
            r=Response()
            self.assertLess(abs(app.apple_clock(r)["unix_seconds"]-datetime.now(timezone.utc).timestamp()),5)
            self.assertEqual(r.headers["Cache-Control"],"no-store")
    def test_apple_only_production_legacy_receipt_and_no_network(self):
        with patch.dict(os.environ,{"VERIFYD_THERAPY_LIFETIME_APPLE_ENABLED":"1"}):
            r=Response()
            with self.assertRaises(HTTPException) as err: app.apple_legacy_receipt(app.LegacyReceipt(receipt="!invalid!"),r)
            self.assertEqual(err.exception.status_code,400)
            self.assertEqual(app._legacy_receipt_result({"status":21007}),{"legacy":False})

if __name__=="__main__":unittest.main()
