"""Disposable PostgreSQL, synthetic identities only. Never uses DATABASE_URL."""
import contextlib, os, sys, types, unittest, uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
if __name__ != "__main__": raise unittest.SkipTest("Standalone disposable PostgreSQL rewards tests")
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
    if t not in ("a","b","op","outsider","review"): raise HTTPException(401)
    return dict(purpose="trust_voice_session" if t!="review" else "safety_apple_review_v1",identity_id=t,session_id="test")
stub("database",get_db=db)
stub("trust_voice_ranks",enabled=lambda:True,_schema=lambda:None)
stub("trust_voice_signaling",_identity_by_id=identity,_verify_token=token)
import verifyd_rewards_shop as shop
app=FastAPI();app.include_router(shop.router,prefix="/trust-voice/ranks")
BASE="/trust-voice/ranks/shop"
os.environ.update({shop.FLAG:"1",shop.PUBLIC:"0","VERIFYD_REWARDS_SHOP_ADMIN_IDS":"op","VERIFYD_REWARDS_SHOP_PILOT_IDS":"a,b"})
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
                cur=c.cursor()
                cur.execute("CREATE SCHEMA "+SCHEMA)
                cur.execute("SET search_path TO "+SCHEMA)
                cur.execute("CREATE TABLE verifyd_identities(id TEXT PRIMARY KEY,status TEXT,email_verified BOOLEAN)")
                cur.execute("CREATE TABLE verifyd_circle_rank_awards(identity_id TEXT REFERENCES verifyd_identities(id) ON DELETE CASCADE,points INTEGER)")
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
            cur.execute("TRUNCATE verifyd_shop_requests,verifyd_shop_events,verifyd_shop_inventory_events,verifyd_circle_rank_awards,verifyd_identities CASCADE")
            cur.execute("INSERT INTO verifyd_identities VALUES ('a','active',TRUE),('b','active',TRUE),('op','active',TRUE),('outsider','active',TRUE),('review','active',TRUE)")
            cur.execute("INSERT INTO verifyd_circle_rank_awards VALUES ('a',250),('b',500)")
            cur.execute("UPDATE verifyd_shop_inventory SET stock=4, enabled=TRUE, landed_cents=100,approved_image='/static/rewards-shop/test.jpg'")
    def stock(self,sku):
        with db() as conn:
            cur=conn.cursor();cur.execute("SELECT stock FROM verifyd_shop_inventory WHERE sku=%s",(sku,));return cur.fetchone()["stock"]
    def test_submit_replay_earn_cancel(self):
        payload=cart(("notebook",1))
        one=call("POST","/requests",json=payload)
        self.assertEqual(one.status_code,202,one.text)
        rid=one.json()["request"]["request_id"]
        self.assertEqual(points("a")["points_available"],100)
        self.assertEqual(points("a")["points_reserved"],150)
        self.assertEqual(call("POST","/requests",json=payload).json()["request"]["request_id"],rid)
        self.assertEqual(self.stock("notebook"),3)
        self.assertEqual(call("POST","/requests",json={**payload,"items":[dict(sku="pencils",quantity=1)]}).status_code,409)
        with db() as conn:conn.cursor().execute("INSERT INTO verifyd_circle_rank_awards VALUES('a',50)")
        self.assertEqual(points("a")["points_available"],150)
        self.assertEqual(call("POST",f"/requests/{rid}/cancel","b").status_code,404)
        self.assertEqual(call("POST",f"/requests/{rid}/cancel").status_code,200)
        self.assertEqual(call("POST",f"/requests/{rid}/cancel").status_code,200)
        self.assertEqual(points("a")["points_available"],300)
        self.assertEqual(self.stock("notebook"),4)
    def test_concurrent_no_overspend(self):
        with ThreadPoolExecutor(max_workers=2) as pool:
            responses=list(pool.map(lambda _:call("POST","/requests",json=cart(("notebook",1))),range(2)))
        self.assertEqual(sorted(r.status_code for r in responses),[202,409])
        self.assertEqual(points("a")["points_available"],100)
    def test_concurrent_no_oversell(self):
        with db() as conn:conn.cursor().execute("UPDATE verifyd_shop_inventory SET stock=1 WHERE sku='notebook'")
        with ThreadPoolExecutor(max_workers=2) as pool:
            responses=list(pool.map(lambda u:call("POST","/requests",u,json=cart(("notebook",1))),["a","b"]))
        self.assertEqual(sorted(r.status_code for r in responses),[202,409])
        self.assertEqual(self.stock("notebook"),0)
    def test_rollback_and_access(self):
        with db() as conn:conn.cursor().execute("UPDATE verifyd_shop_inventory SET stock=0 WHERE sku='pencils'")
        r=call("POST","/requests","b",json=cart(("notebook",1),("pencils",1)))
        self.assertEqual(r.status_code,409);self.assertEqual(self.stock("notebook"),4)
        self.assertEqual(points("b")["points_available"],500)
        self.assertEqual(call("GET","/me","outsider").status_code,403)
        self.assertEqual(call("GET","/me","review").status_code,403)
        self.assertEqual(call("GET","/operator/requests").status_code,403)
    def test_operator_and_delete(self):
        r=call("POST","/requests",json=cart(("pencils",1))).json()["request"]["request_id"]
        path=f"/operator/requests/{r}/review"
        self.assertEqual(call("POST",path,"a",json={"status":"approved"}).status_code,403)
        self.assertEqual(call("POST",path,"op",json={"status":"fulfilled"}).status_code,409)
        self.assertEqual(call("POST",path,"op",json={"status":"approved"}).status_code,200)
        self.assertEqual(call("POST",path,"op",json={"status":"fulfilled"}).status_code,200)
        self.assertEqual(points("a")["points_spent"],100)
        self.assertEqual(points("a")["points_available"],150)
        r2=call("POST","/requests",json=cart(("notebook",1)))
        self.assertEqual(r2.status_code,202,r2.text)
        with db() as conn:conn.cursor().execute("DELETE FROM verifyd_identities WHERE id='a'")
        self.assertEqual(self.stock("notebook"),4)
        self.assertEqual(self.stock("pencils"),3)
    def test_decline_once(self):
        r=call("POST","/requests",json=cart(("pencils",1))).json()["request"]["request_id"]
        for _ in range(2):
            self.assertEqual(call("POST",f"/operator/requests/{r}/review","op",json={"status":"declined"}).status_code,200)
        self.assertEqual(self.stock("pencils"),4)
        self.assertEqual(points("a")["points_available"],250)
if __name__=="__main__":unittest.main(verbosity=2)
