import sys,unittest,types,uuid
from unittest.mock import patch,Mock
from datetime import datetime,timezone,timedelta
from importlib.util import spec_from_file_location,module_from_spec
from pathlib import Path
from fastapi import HTTPException
spec=spec_from_file_location("web", Path(__file__).resolve().parent/"circle_web_billing.py")
web=module_from_spec(spec)
with patch.dict(sys.modules,{"database":types.SimpleNamespace(get_db=Mock())}):
    spec.loader.exec_module(web)

class CircleBilling(unittest.TestCase):
    def setUp(self):
        self.now=datetime(2026,12,20,tzinfo=timezone.utc)
        self.row=dict(subscription_id="I-EXAMPLE12345",reference=uuid.uuid4(),created_at=datetime.now(timezone.utc))
        self.paid={"currency_code":"USD","value":"4.99"}
        self.sub=dict(id=self.row["subscription_id"],custom_id=str(self.row["reference"]),plan_id=web.PLAN,
                      status="ACTIVE",billing_info={"last_payment":{"time":self.now.isoformat(),"amount":self.paid}})
    def state(self):
        return web.verified_status(self.sub,self.row,self.now)
    def test_active(self):
        self.assertEqual("active",self.state())
    def test_reject_wrong_owner_plan_or_override(self):
        for k in ["custom_id","plan_id","id","quantity","plan_overridden"]:
            with patch.dict(self.sub,{k:"wrong"}),self.assertRaises(HTTPException):
                self.state()
    def test_wrong_amount_currency(self):
        for k,v in (("value","0"),("currency_code","EUR")):
            with patch.dict(self.paid,{k:v}):
                self.assertEqual("pending_payment",self.state())
    def test_revoked(self):
        for state in ["EXPIRED","SUSPENDED","APPROVAL_PENDING","APPROVED"]:
            self.sub["status"]=state
            self.assertEqual(state.lower(),self.state())
    def test_cancel(self):
        self.sub["status"]="CANCELLED"
        self.assertEqual("cancelled_paid",self.state())
        self.now+=timedelta(days=31)
        self.assertEqual("cancelled",self.state())
    def test_pending(self):
        self.sub["billing_info"]={}
        self.assertEqual("pending_payment",self.state())
    def test_approval(self):
        link=dict(rel="approve",href="https://www.paypal.com/webapps/billing/subscriptions/approve?ba_token=BA-EXAMPLE")
        self.sub["links"]=[link]
        self.assertEqual(link["href"],web.approval(self.sub))
        link["href"]=link["href"].replace(".com/",".com.example.org/")
        with self.assertRaises(HTTPException):web.approval(self.sub)
    def test_plan(self):
        p=dict(id=web.PLAN,status="ACTIVE",billing_cycles=[dict(tenure_type="REGULAR",total_cycles=0,
            frequency=dict(interval_unit="MONTH",interval_count=1),pricing_scheme=dict(fixed_price=self.paid))],
            payment_preferences=dict(setup_fee=dict(value="0",currency_code="USD")))
        web.check_plan(p)
        p["payment_preferences"]["setup_fee"]["value"]="5"
        with self.assertRaises(HTTPException):web.check_plan(p)
    def test_unlinked_and_expired(self):
        with patch.object(web.requests,"post") as post,patch.object(web,"remote",return_value={}):
            post.return_value.status_code=401
            with self.assertRaises(HTTPException) as err:web.actor("x"*100)
            self.assertEqual(err.exception.status_code,401)
            post.return_value.status_code=200
            post.return_value.json.return_value={"record":{"id":"sample"}}
            with self.assertRaises(HTTPException) as err:web.actor("x"*100)
            self.assertEqual(err.exception.status_code,409)
    def test_no_authorization(self):
        with self.assertRaises(HTTPException):web.actor("")
    def test_block_replay(self):
        self.row["created_at"]-=timedelta(hours=3)
        with self.assertRaises(HTTPException):web.start(self.row,{})
    def test_active_no_duplicate(self):
        with patch.object(web,"actor",return_value=("id","voice")),patch.object(web,"merchant",return_value={}),patch.object(web,"schema"),patch.object(web,"reserve",return_value=self.row),patch.object(web,"remote",return_value=self.sub) as api:
            data=web.resolve("ignored",True)
            self.assertTrue(data["activated"])
            self.assertFalse(data["can_checkout"])
            self.assertEqual(api.call_args.args[0],"GET")
