"""Disposable PostgreSQL, synthetic identities only. Never uses DATABASE_URL."""
import contextlib, os, sys, types, unittest, uuid
from datetime import timedelta
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
if __name__ != "__main__": raise unittest.SkipTest("Standalone disposable PostgreSQL rewards tests")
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
    if t not in ("a","b","op","outsider","review"): raise HTTPException(401)
    return dict(purpose="trust_voice_session" if t!="review" else "safety_apple_review_v1",identity_id=t,session_id="test")
stub("database",get_db=db)
stub("trust_voice_ranks",enabled=lambda:True,_schema=lambda:None)
stub("trust_voice_signaling",_identity_by_id=identity,_verify_token=token)
import verifyd_rewards_shop as shop
TEST_SHIPPING={"recipient":"Fictional Adult","address1":"123 Demo Lane","address2":"","city":"Example","state":"NY","postal_code":"11700","country":"US"}
os.environ.update({shop.SHIPPING_FLAG:"1",shop.SHIPPING_KEY:Fernet.generate_key().decode(),shop.ALERT_FLAG:"0"})

app=FastAPI();app.include_router(shop.router,prefix="/trust-voice/ranks")
BASE="/trust-voice/ranks/shop"
os.environ.update({shop.FLAG:"1",shop.PUBLIC:"0","VERIFYD_REWARDS_SHOP_ADMIN_IDS":"op","VERIFYD_REWARDS_SHOP_PILOT_IDS":"a,b"})
def headers(user): return {"Authorization":"Bearer "+user}
def call(method,path,user="a",**kw):
    with TestClient(app) as c: return c.request(method,BASE+path,headers=headers(user),**kw)
def cart(*items):
    return dict(request_key=str(uuid.uuid4()),items=[dict(sku=s,quantity=q) for s,q in items],shipping=TEST_SHIPPING)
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
            cur.execute("TRUNCATE verifyd_shop_champion_program,verifyd_shop_champion_weeks,verifyd_shop_requests,verifyd_shop_events,verifyd_shop_inventory_events,verifyd_circle_rank_awards,verifyd_identities CASCADE")
            cur.execute("INSERT INTO verifyd_identities VALUES ('a','active',TRUE),('b','active',TRUE),('op','active',TRUE),('outsider','active',TRUE),('review','active',TRUE)")
            cur.execute("""INSERT INTO verifyd_circle_rank_awards(identity_id,points,challenge_id,kind,evidence_ref)
                 SELECT u,5,'classroom:base-'||n,'challenge','classroom-review:base-'||n||':'||u
                 FROM (VALUES('a',100),('b',200)) AS users(u,num) CROSS JOIN LATERAL generate_series(1,num) n""")
            cur.execute("UPDATE verifyd_shop_inventory SET stock=4, enabled=TRUE, landed_cents=100,approved_image='/static/rewards-shop/test.jpg'")
    def stock(self,sku):
        with db() as conn:
            cur=conn.cursor();cur.execute("SELECT stock FROM verifyd_shop_inventory WHERE sku=%s",(sku,));return cur.fetchone()["stock"]
    def test_submit_replay_earn_cancel(self):
        payload=cart(("notebook",1))
        one=call("POST","/requests",json=payload)
        self.assertEqual(one.status_code,202,one.text)
        rid=one.json()["request"]["request_id"]
        self.assertEqual(points("a")["points_available"],200)
        self.assertEqual(points("a")["points_reserved"],300)
        self.assertEqual(call("POST","/requests",json=payload).json()["request"]["request_id"],rid)
        self.assertEqual(self.stock("notebook"),3)
        self.assertEqual(call("POST","/requests",json={**payload,"items":[dict(sku="pencils",quantity=1)]}).status_code,409)
        with db() as conn:conn.cursor().execute("""INSERT INTO verifyd_circle_rank_awards(identity_id,points,challenge_id,kind,evidence_ref)
    SELECT 'a',5,'classroom:extra-'||n,'challenge','classroom-review:extra-'||n||':a' FROM generate_series(1,20) n""")
        self.assertEqual(points("a")["points_available"],300)
        self.assertEqual(call("POST",f"/requests/{rid}/cancel","b").status_code,404)
        self.assertEqual(call("POST",f"/requests/{rid}/cancel").status_code,200)
        self.assertEqual(call("POST",f"/requests/{rid}/cancel").status_code,200)
        self.assertEqual(points("a")["points_available"],600)
        self.assertEqual(self.stock("notebook"),4)
    def test_live_manual_hold_cannot_be_double_spent(self):
        with db() as conn:
            cur=conn.cursor()
            cur.execute("""CREATE TABLE vf_wallet_holds(id TEXT PRIMARY KEY,
                owner_id TEXT NOT NULL REFERENCES verifyd_identities(id) ON DELETE CASCADE,
                item_id TEXT NOT NULL,points INTEGER NOT NULL,state TEXT NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW())""")
            cur.execute("""INSERT INTO vf_wallet_holds(id,owner_id,item_id,points,state)
                VALUES ('hold-a','a','a5-pocket-journal',300,'reviewed'),
                       ('hold-b','b','mini-colored-pencils',200,'guardian')""")
        try:
            self.assertEqual(points("a")["points_available"],200)
            self.assertEqual(points("a")["points_reserved"],300)
            self.assertEqual(points("a")["points_spent"],0)
            self.assertEqual(points("b")["points_available"],800)
            over=call("POST","/requests",json=cart(("notebook",1)))
            self.assertEqual(over.status_code,409)
            self.assertEqual(over.json()["detail"]["error"],"insufficient_points")
            separate=call("POST","/requests",json=cart(("pencils",1)))
            self.assertEqual(separate.status_code,409)
            self.assertEqual(separate.json()["detail"]["error"],"manual_wallet_request_pending")
            self.assertEqual(self.stock("notebook"),4)
            self.assertEqual(self.stock("pencils"),4)
            with db() as conn:
                conn.cursor().execute("UPDATE vf_wallet_holds SET state='cancelled' WHERE id='hold-a'")
            self.assertEqual(points("a")["points_available"],500)
            self.assertEqual(points("b")["points_available"],800)
            result=call("POST","/requests",json=cart(("notebook",1)))
            self.assertEqual(result.status_code,202,result.text)
            self.assertEqual(points("a")["points_reserved"],300)
            self.assertEqual(points("a")["points_available"],200)
        finally:
            with db() as conn:conn.cursor().execute("DROP TABLE vf_wallet_holds")

    def test_manual_hold_champion_count_and_combined_daily_limit(self):
        with db() as conn:
            cur=conn.cursor()
            cur.execute("""CREATE TABLE vf_wallet_holds(id TEXT PRIMARY KEY,
                owner_id TEXT NOT NULL REFERENCES verifyd_identities(id) ON DELETE CASCADE,
                item_id TEXT NOT NULL,points INTEGER NOT NULL,state TEXT NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW())""")
            cur.execute("""INSERT INTO vf_wallet_holds(id,owner_id,item_id,points,state)
                VALUES ('hold-a','a','ultimate-paddlezlam-pro-series-set',10000,'reviewed'),
                       ('h1','b','mini-colored-pencils',200,'cancelled'),
                       ('h2','b','mini-colored-pencils',200,'declined'),
                       ('h3','b','mini-colored-pencils',200,'cancelled')""")
        try:
            with db() as conn:
                cur=conn.cursor()
                self.assertEqual(shop._manual_wallet_usage(cur,"a")["champions"],1)
                self.assertEqual(shop._manual_wallet_usage(cur,"b")["points"],0)
            self.assertEqual(points("a")["points_available"],0)
            self.assertEqual(points("a")["points_reserved"],10000)
            self.assertEqual(points("b")["points_available"],1000)
            result=call("POST","/requests","b",json=cart(("pencils",1)))
            self.assertEqual(result.status_code,409,result.text)
            self.assertEqual(result.json()["detail"]["error"],"daily_request_limit")
        finally:
            with db() as conn:conn.cursor().execute("DROP TABLE vf_wallet_holds")

    def test_concurrent_no_overspend(self):
        with ThreadPoolExecutor(max_workers=2) as pool:
            responses=list(pool.map(lambda _:call("POST","/requests",json=cart(("notebook",1))),range(2)))
        self.assertEqual(sorted(r.status_code for r in responses),[202,409])
        self.assertEqual(points("a")["points_available"],200)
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
        self.assertEqual(points("b")["points_available"],1000)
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
        self.assertEqual(points("a")["points_spent"],200)
        self.assertEqual(points("a")["points_available"],300)
        r2=call("POST","/requests",json=cart(("notebook",1)))
        self.assertEqual(r2.status_code,202,r2.text)
        with db() as conn:conn.cursor().execute("DELETE FROM verifyd_identities WHERE id='a'")
        self.assertEqual(self.stock("notebook"),4)
        self.assertEqual(self.stock("pencils"),3)
    def test_shared_credit_limit_and_private_shop_schedule(self):
        with db() as conn:
            cur=conn.cursor()
            cur.execute("SELECT (NOW() AT TIME ZONE 'America/New_York')::date AS today")
            today=cur.fetchone()["today"]
            start=today-timedelta(weeks=1,days=today.weekday())
            cur.execute("DELETE FROM verifyd_circle_rank_awards WHERE identity_id='a'")
            # Five existing verified assignments qualify for one Champion bonus.
            cur.execute("""INSERT INTO verifyd_circle_rank_awards(identity_id,points,challenge_id,kind,evidence_ref,created_at)
                SELECT 'a',5,'classroom:old-'||n,'challenge','classroom-review:old-'||n||':a',
                %s::date::timestamp AT TIME ZONE 'America/New_York' FROM generate_series(1,5) n""",(start,))
            # A new 5-point completion and Champion share the same 20-point budget.
            cur.execute("""INSERT INTO verifyd_circle_rank_awards(identity_id,points,challenge_id,kind,evidence_ref)
                VALUES('a',5,'classroom:new','challenge','classroom-review:new:a')""")
            shop.credits.schedule(cur,"a","rank","classroom:new",5)
        weekday=today.weekday()<5
        with patch.dict(os.environ,{shop.CHAMPION_FLAG:"1",shop.CHAMPION_START:start.isoformat()}):
            wallet=points("a")
            self.assertEqual(wallet["daily_limit"],20)
            self.assertEqual(wallet["credited_today"],20 if weekday else 0)
            self.assertEqual(wallet["rank_points"],30 if weekday else 25)
            self.assertEqual(wallet["rank_points_pending"],0 if weekday else 5)
            self.assertEqual(wallet["shop_bonus_points"],15 if weekday else 0)
            self.assertEqual(wallet["shop_bonus_pending"],145 if weekday else 160)
            self.assertEqual(wallet["pending_points"],145 if weekday else 165)
            self.assertEqual(wallet["points_available"],45 if weekday else 25)
            next_day=today+timedelta(days=1)
            while next_day.weekday()>=5:next_day+=timedelta(days=1)
            self.assertEqual(wallet["next_credit_date"],next_day.isoformat())
            with db() as conn:
                cur=conn.cursor()
                # This award consumes future capacity but cannot fund the Shop.
                cur.execute("""INSERT INTO verifyd_circle_rank_awards(identity_id,points,challenge_id,kind,evidence_ref)
                    VALUES('a',50,'therapy:studio:test','challenge','studio:test:a')""")
                shop.credits.schedule(cur,"a","rank","therapy:studio:test",50)
                # Keep one more full eligible receipt pending to clear 200 at face value.
                cur.execute("""INSERT INTO verifyd_circle_rank_awards(identity_id,points,challenge_id,kind,evidence_ref)
                    VALUES('a',25,'arcade-logic-explorer','game',%s)""",("arcade-session:"+str(uuid.uuid4()),))
                shop.credits.schedule(cur,"a","rank","arcade-logic-explorer",25)
            self.assertEqual(points("a")["pending_points"],wallet["pending_points"]+25)
            self.assertEqual(points("a")["points_available"],wallet["points_available"])
            result=call("POST","/requests",json=cart(("pencils",1)))
            self.assertEqual(result.status_code,409,result.text)
            self.assertEqual(result.json()["detail"]["error"],"insufficient_points")
            self.assertEqual(points("b")["pending_points"],0)
    def test_existing_champion_bonus_is_not_rescheduled(self):
        with db() as conn:
            cur=conn.cursor()
            cur.execute("SELECT date_trunc('week',NOW() AT TIME ZONE 'America/New_York')::date - 7 AS start")
            start=cur.fetchone()["start"]
            cur.execute("""UPDATE verifyd_circle_rank_awards SET created_at=%s::date::timestamp
                AT TIME ZONE 'America/New_York' WHERE identity_id='a'""",(start,))
            cur.execute("""INSERT INTO verifyd_shop_champion_weeks(identity_id,week_start,stretch,points)
                VALUES('a',%s,TRUE,160)""",(start,))
        with patch.dict(os.environ,{shop.CHAMPION_FLAG:"1",shop.CHAMPION_START:start.isoformat()}):
            wallet=points("a")
            self.assertEqual(wallet["shop_bonus_points"],160)
            self.assertEqual(wallet["pending_points"],0)
            self.assertEqual(wallet["points_available"],660)
            self.assertIsNone(wallet["next_credit_date"])
    def test_champion_weeks_and_reservation(self):
        # Synthetic data only, 28 finished local weeks; 2 teacher-reviewed
        # assignments and 1 verified Explorer game per week. Old awards/
        # current-week awards and unsupported sources do not count.
        with db() as conn:
            cur=conn.cursor()
            cur.execute("SELECT date_trunc('week',NOW() AT TIME ZONE 'America/New_York')::date AS monday")
            monday=cur.fetchone()["monday"]
            start=monday-timedelta(weeks=28)
            for week in range(28):
                day=start+timedelta(weeks=week,days=2)
                for j in range(2):
                    cur.execute("""INSERT INTO verifyd_circle_rank_awards(identity_id,points,challenge_id,kind,evidence_ref,created_at)
                        VALUES('a',3,%s,'challenge',%s,%s::date::timestamp AT TIME ZONE 'America/New_York')""",
                        (f"classroom:{week}-{j}",f"classroom-review:{week}-{j}:a",day))
                game_list=[(g,l) for g in sorted(shop.ARCADE_GAMES) for l in ("explorer","expert")]+[(g,"beginner") for g in sorted(shop.ARCADE_GAMES)]
                game,level=game_list[week] if week<12 else game_list[22+(week-12)%11] if week<23 else game_list[12+week-23]
                cur.execute("""INSERT INTO verifyd_circle_rank_awards(identity_id,points,challenge_id,kind,evidence_ref,created_at)
                    VALUES('a',%s,%s,'game',%s,%s::date::timestamp AT TIME ZONE 'America/New_York')""",
                    (shop.GAME_LEVEL_POINTS[level],f"arcade-{game}-{level}","arcade-session:"+str(uuid.uuid4()),day))
            # Current local week and pre-program awards must not count.
            for i,day in enumerate((monday,start-timedelta(days=1))):
                for j in range(4):
                    cur.execute("""INSERT INTO verifyd_circle_rank_awards(identity_id,points,challenge_id,kind,evidence_ref,created_at)
                        VALUES('a',3,%s,'challenge',%s,%s::date::timestamp AT TIME ZONE 'America/New_York')""",
                        (f"classroom:excluded-{i}-{j}",f"classroom-review:excluded-{i}-{j}:a",day))
            # Choose a sufficient original rank balance (not a fabricated week).
            cur.execute("""INSERT INTO verifyd_circle_rank_awards(identity_id,points,challenge_id,kind,evidence_ref,created_at)
                    SELECT 'a',5,'classroom:historical-'||n,'challenge','classroom-review:historical-'||n||':a',
                    (%s::date - 1)::timestamp AT TIME ZONE 'America/New_York' FROM generate_series(1,2000) n""",(start,))
            cur.execute("""UPDATE verifyd_shop_inventory SET landed_cents=6900 WHERE sku='paddlezlam-pro-set'""")
        with patch.dict(os.environ,{shop.CHAMPION_FLAG:"1",shop.CHAMPION_START:start.isoformat()}):
            response=call("GET","/me").json()
            self.assertEqual(response["champion"]["qualifying_weeks"],28)
            self.assertEqual(response["champion"]["stretch_weeks"],17)
            wallet=response["balance"]
            self.assertEqual(wallet["shop_bonus_points"]+wallet["shop_bonus_pending"],28*160)
            self.assertLessEqual(wallet["shop_bonus_points"],20)
            self.assertEqual(wallet["pending_points"],wallet["shop_bonus_pending"])
            self.assertTrue(response["champion"]["ready"])
            with ThreadPoolExecutor(max_workers=2) as pool:
                snapshots=list(pool.map(lambda _:call("GET","/me").json(),range(2)))
            self.assertTrue(all(x["balance"]==wallet for x in snapshots))
            payload=cart(("paddlezlam-pro-set",1))
            first=call("POST","/requests",json=payload)
            self.assertEqual(first.status_code,202,first.text)
            rid=first.json()["request"]["request_id"]
            self.assertEqual(call("POST","/requests",json=payload).json()["request"]["request_id"],rid)
            blocked=call("POST","/requests",json=cart(("spikeball-standard-kit",1)))
            self.assertEqual(blocked.status_code,409,blocked.text)
            self.assertEqual(blocked.json()["detail"]["error"],"champion_milestone_locked")
            self.assertEqual(call("POST",f"/requests/{rid}/cancel").status_code,200)
            self.assertTrue(call("GET","/me").json()["champion"]["ready"])
            self.assertEqual(call("GET","/me","b").json()["champion"]["qualifying_weeks"],0)
            with patch.dict(os.environ,{shop.CHAMPION_START:(start-timedelta(weeks=1)).isoformat()}):
                self.assertFalse(call("GET","/me").json()["champion"]["enabled"])
                self.assertEqual(points("a"),wallet)
        self.assertEqual(points("a"),wallet)
        self.assertEqual(call("POST","/requests",json=cart(("paddlezlam-pro-set",1))).json()["detail"]["error"],"champion_milestone_locked")
    def test_premium_cost_cap(self):
        with db() as conn:
            with self.assertRaises(psycopg2.errors.CheckViolation):
                conn.cursor().execute("UPDATE verifyd_shop_inventory SET landed_cents=1000 WHERE sku='notebook'")
        with db() as conn:
            conn.cursor().execute("UPDATE verifyd_shop_inventory SET landed_cents=7499 WHERE sku='spikeball-standard-kit'")
    def test_shipping_address_access_and_alert_once(self):
        body=cart(("pencils",1))
        missing={k:v for k,v in body.items() if k!="shipping"}
        self.assertEqual(call("POST","/requests",json=missing).status_code,422)
        r=call("POST","/requests",json=body);self.assertEqual(r.status_code,202,r.text)
        rid=r.json()["request"]["request_id"]
        self.assertNotIn("Demo Lane",r.text)
        self.assertNotIn("Demo Lane",call("GET","/operator/requests","op").text)
        self.assertEqual(call("GET",f"/operator/requests/{rid}/shipping","a").status_code,403)
        ship=call("GET",f"/operator/requests/{rid}/shipping","op")
        self.assertEqual(ship.status_code,200,ship.text);self.assertEqual(ship.json()["shipping"],TEST_SHIPPING)
        self.assertEqual(call("POST","/requests",json={**body,"shipping":{**TEST_SHIPPING,"city":"Other"}}).status_code,409)
        with db() as conn:
            cur=conn.cursor();cur.execute("SELECT sealed FROM verifyd_shop_shipping WHERE request_id=%s",(rid,))
            self.assertNotIn("Demo Lane",cur.fetchone()["sealed"])
            cur.execute("SELECT COUNT(*) AS n FROM verifyd_shop_alerts WHERE request_id=%s",(rid,))
            self.assertEqual(cur.fetchone()["n"],1)
        self.assertEqual(call("POST",f"/requests/{rid}/cancel").status_code,200)
        self.assertEqual(call("GET",f"/operator/requests/{rid}/shipping","op").status_code,404)

    def test_alert_outbox_claim_once_and_rate_limit(self):
        request=call("POST","/requests",json=cart(("pencils",1))).json()["request"]
        rid=request["request_id"]
        delivered=[]
        mail=types.ModuleType("emailer")
        def fake(payload):
            delivered.append(payload)
            return {"accepted":True,"provider_message_id":"synthetic-provider"}
        mail._send_with_status=fake
        with patch.dict(sys.modules,{"emailer":mail}),patch.dict(os.environ,{shop.ALERT_FLAG:"1","RESEND_API_KEY":"fictional-only"}):
            with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(lambda _:shop.deliver_alert(rid),range(2)))
        self.assertEqual(len(delivered),1)
        self.assertEqual(delivered[0]["to"],["support@vfvid.com"])
        self.assertNotIn(TEST_SHIPPING["address1"],str(delivered))
        self.assertEqual(call("POST",f"/operator/requests/{rid}/alert","op").status_code,409)
        self.assertEqual(call("POST",f"/requests/{rid}/cancel").status_code,200)
        for _ in range(2):
            response=call("POST","/requests",json=cart(("pencils",1)))
            self.assertEqual(response.status_code,202,response.text)
            self.assertEqual(call("POST",f"/requests/{response.json()['request']['request_id']}/cancel").status_code,200)
        blocked=call("POST","/requests",json=cart(("pencils",1)))
        self.assertEqual(blocked.status_code,409)
        self.assertEqual(blocked.json()["detail"]["error"],"daily_request_limit")
    def test_decline_once(self):
        r=call("POST","/requests",json=cart(("pencils",1))).json()["request"]["request_id"]
        for _ in range(2):
            self.assertEqual(call("POST",f"/operator/requests/{r}/review","op",json={"status":"declined"}).status_code,200)
        self.assertEqual(self.stock("pencils"),4)
        self.assertEqual(points("a")["points_available"],500)
if __name__=="__main__":unittest.main(verbosity=2)
