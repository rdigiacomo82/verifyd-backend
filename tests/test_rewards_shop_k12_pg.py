"""Disposable PostgreSQL, synthetic identities only. Never uses DATABASE_URL."""
import contextlib, os, sys, types, unittest, uuid
from datetime import timedelta
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
if __name__ not in ("__main__","rewards_shop_browser_fixture"): raise unittest.SkipTest("Standalone disposable PostgreSQL rewards tests")
from cryptography.fernet import Fernet
import psycopg2
from psycopg2.extras import RealDictCursor
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
for key in list(os.environ):
    if key.startswith("PG") and key!="PGPASSWORD": os.environ.pop(key)
SCHEMA="shop_test_"+uuid.uuid4().hex
def connect():
    return psycopg2.connect(host="127.0.0.1",hostaddr="127.0.0.1",dbname="postgres",
        user=os.getenv("SHOP_TEST_USER","postgres"),port=int(os.getenv("SHOP_TEST_PORT","55493")),
        connect_timeout=3,cursor_factory=RealDictCursor)
@contextlib.contextmanager
def db():
    conn=connect()
    try:
        with conn:
            conn.cursor().execute("SET search_path TO "+SCHEMA)
            yield conn
    finally: conn.close()
def stub(name,**kw):
    m=types.ModuleType(name);m.__dict__.update(kw);sys.modules[name]=m
def identity(uid):
    with db() as conn:
        cur=conn.cursor();cur.execute("SELECT * FROM verifyd_identities WHERE id=%s",(uid,))
        return cur.fetchone()
def token(t):
    if t not in ("a","b","op","outsider","review","child","guardian","otherguardian"): raise HTTPException(401)
    return dict(purpose="trust_voice_session" if t!="review" else "safety_apple_review_v1",identity_id=t,session_id="test")
stub("database",get_db=db)
stub("trust_voice_ranks",enabled=lambda:True,_schema=lambda:None)
stub("trust_voice_signaling",_identity_by_id=identity,_verify_token=token)
import verifyd_rewards_shop as shop
import verifyd_shared_wallet as wallet
TEST_SHIPPING={"recipient":"Fictional Adult","address1":"123 Demo Lane","address2":"","city":"Example","state":"NY","postal_code":"11700","country":"US"}
os.environ.update({shop.SHIPPING_FLAG:"1",shop.SHIPPING_KEY:Fernet.generate_key().decode(),shop.ALERT_FLAG:"0"})

app=FastAPI();app.include_router(shop.router,prefix="/trust-voice/ranks")
app.include_router(wallet.router,prefix="/trust-voice/ranks")
BASE="/trust-voice/ranks/shop"
os.environ.update({shop.FLAG:"1",shop.PUBLIC:"0","VERIFYD_REWARDS_SHOP_ADMIN_IDS":"op","VERIFYD_REWARDS_SHOP_PILOT_IDS":"a,b",shop.K12_FLAG:"1",shop.K12_IDS:"child",shop.GUARDIAN_IDS:"guardian,otherguardian"})
def headers(user): return {"Authorization":"Bearer "+user}
def call(method,path,user="a",**kw):
    with TestClient(app) as c: return c.request(method,BASE+path,headers=headers(user),**kw)
def cart(*items):
    return dict(request_key=str(uuid.uuid4()),items=[dict(sku=s,quantity=q) for s,q in items])
def points(user):
    return call("GET","/me",user).json()["balance"]

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        c=connect()
        try:
            with c:
                cur=c.cursor();cur.execute("CREATE SCHEMA "+SCHEMA);cur.execute("SET search_path TO "+SCHEMA)
                cur.execute("CREATE TABLE verifyd_identities(id TEXT PRIMARY KEY,status TEXT,email_verified BOOLEAN)")
                cur.execute("CREATE TABLE verifyd_circle_rank_awards(identity_id TEXT REFERENCES verifyd_identities(id) ON DELETE CASCADE,points INTEGER,challenge_id TEXT,kind TEXT,evidence_ref TEXT,created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),UNIQUE(identity_id,challenge_id))")
                shop.credits.migrate(cur)
        finally:c.close()
        shop.schema()
    @classmethod
    def tearDownClass(cls):
        c=connect()
        try:
            with c:c.cursor().execute("DROP SCHEMA "+SCHEMA+" CASCADE")
        finally:c.close()
    def setUp(self):
        with db() as conn:
            cur=conn.cursor()
            cur.execute("TRUNCATE verifyd_shop_champion_program,verifyd_shop_champion_weeks,verifyd_shop_requests,verifyd_shop_events,verifyd_shop_inventory_events,verifyd_shop_k12_enrollment,verifyd_circle_rank_awards,verifyd_identities CASCADE")
            cur.execute("INSERT INTO verifyd_identities VALUES ('a','active',TRUE),('b','active',TRUE),('op','active',TRUE),('outsider','active',TRUE),('review','active',TRUE),('child','active',TRUE),('guardian','active',TRUE),('otherguardian','active',TRUE)")
            cur.execute("UPDATE verifyd_shop_inventory SET stock=4, enabled=TRUE, landed_cents=100,approved_image='/static/rewards-shop/test.jpg'")
    def check(self,method,path,user,status,**kwargs):
        r=call(method,path,user,**kwargs);self.assertEqual(r.status_code,status,r.text);return r.json()
    def enroll(self):
        data=dict(learner_id="child",guardian_id="guardian",grade=2,review_ref=str(uuid.uuid4()),fictional_accounts_verified=True,guardian_relationship_reviewed=True,privacy_notice_reviewed=True)
        self.check("POST","/operator/k12/enroll","child",403,json=data)
        self.check("POST","/operator/k12/enroll","op",201,json=data)
        self.check("POST","/operator/k12/enroll","op",409,json=data)
    def consent(self):
        self.check("GET","/me","child",403)
        self.check("POST","/guardian/child/consent","otherguardian",404,json=dict(policy=shop.K12_POLICY,optional_program=True))
        self.check("POST","/guardian/child/consent","guardian",200,json=dict(policy=shop.K12_POLICY,optional_program=True))
    def earn(self):
        with db() as conn:
            cur=conn.cursor()
            cur.execute("""INSERT INTO verifyd_circle_rank_awards(identity_id,points,challenge_id,kind,evidence_ref) VALUES
                
                ('child',500,'therapy:practice:fake','challenge','practice-review:fake:child'),
                ('child',500,'therapy:studio:fake','game','anything'),
                ('child',500,'unverified','game','anything')""")
            cur.execute("""INSERT INTO verifyd_circle_rank_awards(identity_id,points,challenge_id,kind,evidence_ref)
                SELECT u,5,'classroom:fixture-'||n,'challenge','classroom-review:fixture-'||n||':'||u
                FROM (VALUES('child',60),('a',100)) AS users(u,num) CROSS JOIN LATERAL generate_series(1,num) n""")
    def test_k12_consent_redemption_isolation(self):
        self.enroll()
        with db() as conn:conn.cursor().execute("INSERT INTO verifyd_circle_rank_awards(identity_id,points,challenge_id,kind,evidence_ref) VALUES('child',999,'classroom:before','challenge','classroom-review:before:child')")
        self.consent();self.earn()
        cat=self.check("GET","/catalog","child",200)
        self.assertNotIn("notebook",[p['sku'] for p in cat['products']]);self.assertIn("pencils",[p['sku'] for p in cat['products']]);self.assertEqual(cat['balance']['points_earned'],300)
        self.check("POST","/requests","child",403,json=cart(("notebook",1)))
        self.check("POST","/requests","child",403,json=cart(("paddlezlam-pro-set",1)))
        self.assertEqual(self.check("GET","/me","a",200)['balance']['points_earned'],500)
        payload=cart(("pencils",1))
        self.check("POST","/requests","child",422,json={**payload,"shipping":TEST_SHIPPING})
        r=self.check("POST","/requests","child",202,json=payload)['request'];rid=r['request_id']
        self.assertTrue(r['guardian_approval_required']);self.assertEqual(points("child")['points_reserved'],200)
        self.assertEqual(self.check("POST","/requests","child",202,json=payload)['request']['request_id'],rid)
        self.check("GET",f"/operator/requests/{rid}/shipping","op",404)
        self.check("POST",f"/operator/requests/{rid}/review","op",409,json={'status':'approved'})
        self.check("POST",f"/guardian/child/requests/{rid}/approve","otherguardian",404,json={"shipping":TEST_SHIPPING})
        self.check("GET","/guardian/child/requests","otherguardian",404)
        self.check("GET","/me","guardian",403)
        r=self.check("GET","/guardian/child/requests","guardian",200)
        self.assertNotIn('classroom:',str(r));self.assertNotIn('therapy:',str(r));self.assertNotIn('balance',r)
        self.check("POST",f"/guardian/child/requests/{rid}/approve","guardian",200,json={"shipping":TEST_SHIPPING})
        self.check("POST",f"/guardian/child/requests/{rid}/approve","guardian",200,json={"shipping":TEST_SHIPPING})
        self.assertEqual(self.check("GET",f"/operator/requests/{rid}/shipping","op",200)["shipping"],TEST_SHIPPING)
        self.check("POST",f"/operator/requests/{rid}/review","op",200,json={'status':'approved'})
        # Revoke even after approval: return inventory and points; no fulfillment.
        self.assertEqual(self.check("POST","/guardian/child/revoke","guardian",200)['released_requests'],1)
        self.assertEqual(self.check("POST","/guardian/child/revoke","guardian",200)['released_requests'],0)
        self.check("GET","/me","child",403)
        self.check("POST",f"/operator/requests/{rid}/review","op",403,json={'status':'fulfilled'})
        self.check("POST","/guardian/child/consent","guardian",409,json=dict(policy=shop.K12_POLICY,optional_program=True))
        with db() as conn:
            cur=conn.cursor();cur.execute("SELECT stock FROM verifyd_shop_inventory WHERE sku='pencils'");self.assertEqual(cur.fetchone()['stock'],4)
            cur.execute("SELECT status FROM verifyd_shop_requests WHERE request_id=%s",(rid,));self.assertEqual(cur.fetchone()['status'],'declined')
    def test_public_and_cohort_fail_closed(self):
        self.enroll();self.consent();self.earn()
        with patch.dict(os.environ,{shop.PUBLIC:'1'}):
            self.check('GET','/me','outsider',403);self.check('GET','/me','child',403)
        with patch.dict(os.environ,{shop.K12_FLAG:'0'}):self.check('GET','/me','child',403)
        with patch.dict(os.environ,{'VERIFYD_REWARDS_SHOP_PILOT_IDS':'a,b,child'}):self.check('GET','/me','child',403)
        with db() as conn:conn.cursor().execute("UPDATE verifyd_identities SET status='disabled' WHERE id='guardian'")
        self.check('GET','/me','child',403)
    def test_learner_opt_out(self):
        self.enroll();self.consent();self.earn()
        self.check('POST','/requests','child',202,json=cart(('pencils',1)))
        self.assertEqual(self.check('POST','/k12/opt-out','child',200)['released_requests'],1)
        self.check('GET','/access','child',403)
        self.check('GET','/access','a',200)
        self.check('GET','/access','guardian',200)
        self.check('GET','/access','outsider',403)
    def test_approval_then_fulfillment(self):
        self.enroll();self.consent();self.earn()
        rid=self.check('POST','/requests','child',202,json=cart(('pencils',1)))['request']['request_id']
        self.check('POST',f'/guardian/child/requests/{rid}/approve','guardian',422)
        self.check('POST',f'/guardian/child/requests/{rid}/approve','guardian',200,json={'shipping':TEST_SHIPPING})
        self.check('POST',f'/operator/requests/{rid}/review','op',200,json={'status':'approved'})
        self.check('POST',f'/operator/requests/{rid}/review','op',200,json={'status':'fulfilled'})
        self.check('GET',f'/operator/requests/{rid}/shipping','op',404)
        self.assertEqual(points('child')['points_spent'],200)
        self.assertEqual(points('child')['points_available'],100)

class CrossLedgerTests(unittest.TestCase):
    """Run both real routers in the same disposable database, with no external delivery."""

    @classmethod
    def setUpClass(cls):
        Tests.setUpClass()
        cls.addClassCleanup(Tests.tearDownClass)
        cls.addClassCleanup(setattr, shop, "_READY", False)
        with db() as conn:
            conn.cursor().execute("""
                ALTER TABLE verifyd_identities ADD COLUMN handle TEXT,
                    ADD COLUMN handle_lower TEXT, ADD COLUMN email_lower TEXT;
                CREATE TABLE vf_org_requests(name TEXT, email TEXT, state TEXT, identity_id TEXT);
                INSERT INTO vf_org_requests VALUES ('verifyd','op@example.invalid','active','op');
            """)
        wallet._schema()
        cls.addClassCleanup(setattr, wallet, "_READY", False)

    def setUp(self):
        self.fixture = Tests("test_k12_consent_redemption_isolation")
        self.fixture.setUp()
        self.enterContext(patch.dict(os.environ, {"VERIFYD_WALLET_REQUESTS":"1"}))
        with db() as conn:
            conn.cursor().execute("""
                UPDATE verifyd_identities SET handle=id,handle_lower=id,email_lower=id||'@example.invalid';
                UPDATE verifyd_identities SET handle='VeriFYD',handle_lower='verifyd' WHERE id='op';
            """)

    def act(self, user, action, expected=200, **kw):
        return self.fixture.check("POST", "/wallet/action", user, expected,
                                  json=dict(action=action, **kw))

    def enroll_wallet(self, user="a", guardian=None):
        self.act(user, "enroll")
        mid = self.fixture.check("GET","/wallet",user,200)["membership"]["id"]
        if guardian:
            self.act("op","link",id=mid,verified=True,guardian_handle=guardian)
            self.act(guardian,"consent",id=mid)
        else:
            self.act("op","adult",id=mid,verified=True)
        return mid

    def hold(self):
        return dict(action="reserve", item_id="mini-colored-pencils", request_key=str(uuid.uuid4()))

    def order(self):
        return {**cart(("pencils",1)), "shipping":TEST_SHIPPING}

    def test_checkout_first_blocks_wallet_and_mixed_daily_retries(self):
        self.fixture.earn()
        self.enroll_wallet()
        request = self.order()
        one = self.fixture.check("POST","/requests","a",202,json=request)
        rid = one["request"]["request_id"]
        self.assertTrue(self.fixture.check("POST","/requests","a",202,json=request)["replayed"])
        self.assertEqual(self.act("a", **self.hold(), expected=409)["detail"]["error"],
                         "checkout_request_pending")
        self.fixture.check("POST",f"/operator/requests/{rid}/review","op",200,json={"status":"approved"})
        self.act("a", **self.hold(), expected=409)
        self.fixture.check("POST",f"/operator/requests/{rid}/review","op",200,json={"status":"declined"})
        payload = self.hold()
        self.act("a", **payload)
        hold_id = self.fixture.check("GET","/wallet","a",200)["requests"][0]["id"]
        self.act("a","cancel",id=hold_id)
        self.act("a", **payload)
        last = self.fixture.check("POST","/requests","a",202,json=self.order())
        self.fixture.check("POST","/requests/"+last["request"]["request_id"]+"/cancel","a",200)
        self.act("a", **self.hold(), expected=429)
        self.assertEqual(self.fixture.check("POST","/requests","a",409,json=self.order())
                         ["detail"]["error"], "daily_request_limit")
        self.assertEqual(points("a")["points_available"],500)
        with db() as conn:
            conn.cursor().execute("UPDATE verifyd_shop_requests SET created_at=NOW()-INTERVAL '25 hours'")
        self.act("a", **self.hold())

    def test_concurrent_holds_from_distinct_routers_never_overlap(self):
        from threading import Barrier
        self.fixture.earn()
        self.enroll_wallet()
        gate = Barrier(2)
        def post(path, payload):
            gate.wait(timeout=10)
            return call("POST",path,"a",json=payload)
        with ThreadPoolExecutor(max_workers=2) as workers:
            first = workers.submit(post, "/requests", self.order())
            second = workers.submit(post, "/wallet/action", self.hold())
            statuses = first.result().status_code, second.result().status_code
        # The 500 point wallet could afford both 200 point requests. Only one
        # path is allowed to reserve, independently of which lock is won.
        self.assertIn(statuses, ((202,409),(409,200)))
        self.assertEqual(points("a")["points_reserved"],200)
        self.assertEqual(self.fixture.check("GET","/wallet","a",200)["balance"]["points_reserved"],200)
        with db() as conn:
            cur=conn.cursor()
            cur.execute("SELECT stock FROM verifyd_shop_inventory WHERE sku='pencils'")
            self.assertEqual(cur.fetchone()["stock"],3 if statuses[0]==202 else 4)

    def test_manual_student_cannot_enter_adult_checkout_or_change_guardian(self):
        self.fixture.earn()
        self.enroll_wallet("a","guardian")
        self.fixture.check("GET","/access","a",403)
        self.fixture.check("POST","/requests","a",403,json=self.order())
        self.enroll_wallet("child","otherguardian")
        data=dict(learner_id="child",guardian_id="guardian",grade=2,review_ref=str(uuid.uuid4()),
                  fictional_accounts_verified=True,guardian_relationship_reviewed=True,
                  privacy_notice_reviewed=True)
        self.fixture.check("POST","/operator/k12/enroll","op",403,json=data)

    def test_guardian_wallet_revoke_releases_checkout_and_purges_shipping(self):
        self.fixture.enroll()
        self.fixture.consent()
        self.fixture.earn()
        mid=self.enroll_wallet("child","guardian")
        rid=self.fixture.check("POST","/requests","child",202,json=cart(("pencils",1)))["request"]["request_id"]
        self.fixture.check("POST",f"/guardian/child/requests/{rid}/approve","guardian",200,json={"shipping":TEST_SHIPPING})
        self.fixture.check("POST",f"/operator/requests/{rid}/review","op",200,json={"status":"approved"})
        self.act("guardian","revoke",id=mid)
        self.fixture.check("GET","/access","child",403)
        self.fixture.check("POST",f"/operator/requests/{rid}/review","op",403,json={"status":"fulfilled"})
        with db() as conn:
            cur=conn.cursor()
            cur.execute("""SELECT status, (SELECT COUNT(*) FROM verifyd_shop_shipping) AS addresses,
                           (SELECT stock FROM verifyd_shop_inventory WHERE sku='pencils') AS stock,
                           (SELECT state FROM verifyd_shop_alerts WHERE request_id=%s) AS alert
                           FROM verifyd_shop_requests WHERE request_id=%s""",(rid,rid))
            self.assertEqual(cur.fetchone(),dict(status="declined",addresses=0,stock=4,alert="cancelled"))

    def test_checkout_revoke_releases_manual_hold(self):
        self.fixture.enroll()
        self.fixture.consent()
        self.fixture.earn()
        self.enroll_wallet("child","guardian")
        self.act("child", **self.hold())
        self.fixture.check("POST","/guardian/child/revoke","guardian",200)
        self.act("child", **self.hold(), expected=403)
        with db() as conn:
            cur=conn.cursor()
            cur.execute("SELECT state FROM vf_wallet_holds WHERE owner_id='child'")
            self.assertEqual(cur.fetchone()["state"],"cancelled")

    def test_wallet_withdrawal_cannot_override_adult_checkout_approval(self):
        self.fixture.earn()
        mid=self.enroll_wallet()
        rid=self.fixture.check("POST","/requests","a",202,json=self.order())["request"]["request_id"]
        self.fixture.check("POST",f"/operator/requests/{rid}/review","op",200,json={"status":"approved"})
        self.act("a","cancel_access",409,id=mid)
        self.assertEqual(self.fixture.check("GET","/wallet","a",200)["membership"]["state"],"adult")
        self.assertEqual(points("a")["points_reserved"],200)
        self.fixture.check("POST",f"/operator/requests/{rid}/review","op",200,json={"status":"declined"})
        self.act("a","cancel_access",id=mid)
        self.fixture.check("GET","/access","a",403)

    def test_legacy_mixed_owner_can_still_cancel_without_balance_disclosure(self):
        self.fixture.earn()
        self.enroll_wallet()
        rid=self.fixture.check("POST","/requests","a",202,json=self.order())["request"]["request_id"]
        with db() as conn:
            conn.cursor().execute("UPDATE vf_wallet_members SET state='closed' WHERE owner_id='a'")
        self.fixture.check("GET","/me","a",403)
        self.fixture.check("POST",f"/requests/{rid}/cancel","b",404)
        result=self.fixture.check("POST",f"/requests/{rid}/cancel","a",200)
        self.assertNotIn("balance",result)
        self.assertEqual(result["request"]["status"],"cancelled")
        with db() as conn:
            cur=conn.cursor()
            cur.execute("""SELECT stock,(SELECT COUNT(*) FROM verifyd_shop_shipping) AS addresses
                        FROM verifyd_shop_inventory WHERE sku='pencils'""")
            self.assertEqual(cur.fetchone(),dict(stock=4,addresses=0))

    def test_designated_learner_cannot_be_adult_or_guardian_before_enrollment(self):
        self.act("child","enroll")
        mid=self.fixture.check("GET","/wallet","child",200)["membership"]["id"]
        self.act("op","adult",403,id=mid,verified=True)
        self.act("a","enroll")
        adult=self.fixture.check("GET","/wallet","a",200)["membership"]["id"]
        self.act("op","link",403,id=adult,verified=True,guardian_handle="child")
        self.fixture.enroll()
        self.fixture.consent()
        self.fixture.earn()
        self.fixture.check("GET","/access","child",403)
        self.act("op","link",id=mid,verified=True,guardian_handle="guardian")
        self.act("guardian","consent",id=mid)
        self.fixture.check("GET","/access","child",200)

    def test_guardian_withdrawal_rolls_back_both_ledgers_on_error(self):
        self.fixture.enroll()
        self.fixture.consent()
        self.fixture.earn()
        mid=self.enroll_wallet("child","guardian")
        self.fixture.check("POST","/requests","child",202,json=cart(("pencils",1)))
        with patch.object(shop, "_event", side_effect=HTTPException(503)):
            self.act("guardian","revoke",503,id=mid)
        self.assertEqual(self.fixture.check("GET","/wallet","child",200)["membership"]["state"],"student")
        self.assertEqual(points("child")["points_reserved"],200)
        with db() as conn:
            cur=conn.cursor()
            cur.execute("SELECT stock FROM verifyd_shop_inventory WHERE sku='pencils'")
            self.assertEqual(cur.fetchone()["stock"],3)
        self.act("guardian","revoke",id=mid)
        self.fixture.check("GET","/access","child",403)

if __name__=='__main__':unittest.main(verbosity=2)
