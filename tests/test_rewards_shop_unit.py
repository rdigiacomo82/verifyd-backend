"""No network, production auth or database; focused arithmetic/validation checks."""
import sys, types, unittest, uuid, os
from tempfile import TemporaryDirectory
from datetime import datetime, timezone
from cryptography.fernet import Fernet
from pathlib import Path
from unittest.mock import patch, Mock
from fastapi import HTTPException
from pydantic import ValidationError
if __name__ != "__main__": raise unittest.SkipTest("Standalone rewards shop unit tests")
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
db=types.ModuleType("database")
db.get_db=lambda: (_ for _ in ()).throw(AssertionError("Unexpected DB connection"))
sys.modules["database"]=db
import verifyd_rewards_shop as shop

class Tests(unittest.TestCase):
    def test_manual_wallet_usage_optional_schema(self):
        cur=Mock()
        cur.fetchone.return_value={"holds":None}
        self.assertEqual(shop._manual_wallet_usage(cur,"owner"),dict(points=0,active=0,recent=0,champions=0))
        self.assertEqual(cur.execute.call_count,1)

    def test_manual_wallet_usage_owner_scoped(self):
        cur=Mock()
        cur.fetchone.side_effect=[{"holds":"vf_wallet_holds"},{"points":300,"active":1,"recent":2,"champions":0}]
        self.assertEqual(shop._manual_wallet_usage(cur,"owner"),dict(points=300,active=1,recent=2,champions=0))
        query,args=cur.execute.call_args.args
        self.assertIn("WHERE owner_id=%s",query)
        self.assertEqual(args[-1],"owner")
        self.assertIn("guardian",args[0])
        self.assertIn("reviewed",args[0])
        self.assertNotIn("cancelled",args[0])

    def test_balance(self):
        self.assertEqual(shop.summarize(500,125,100), dict(points_earned=500,points_reserved=125,
                         points_spent=100,points_used=225,points_available=275))
        self.assertEqual(shop.summarize(550,125,100)["points_available"],325)
        self.assertEqual(shop.summarize(550,0,100)["points_available"],450)
        self.assertEqual(shop.summarize(10,0,100)["points_available"],0)
    def test_price_is_server_defined(self):
        for bad in ({"sku":"notebook","quantity":1,"points":1},{"sku":"notebook","quantity":True},
                    {"sku":"notebook","quantity":0},{"sku":"notebook","quantity":4}):
            with self.assertRaises(ValidationError): shop.Line(**bad)
    def test_normalization(self):
        a=shop.Line(sku="notebook",quantity=1)
        b=shop.Line(sku="pencils",quantity=2)
        self.assertEqual(shop.fingerprint(shop.normalize([a,b])),shop.fingerprint(shop.normalize([b,a])))
        self.assertNotEqual(shop.fingerprint(shop.normalize([a,b])),shop.fingerprint(shop.normalize([a])))
        for lines in ([a,a],[shop.Line(sku="fake",quantity=1)],[shop.Line(sku="notebook",quantity=3),shop.Line(sku="pencils",quantity=3)]):
            with self.assertRaises(HTTPException): shop.normalize(lines)
    def test_disabled(self):
        with patch.dict("os.environ",{shop.FLAG:"0"}):
            ranking=types.ModuleType("trust_voice_ranks"); ranking.enabled=lambda: True
            signaling=types.ModuleType("trust_voice_signaling"); signaling._verify_token=lambda _: self.fail("Auth should not run")
            signaling._identity_by_id=lambda _: None
            with patch.dict(sys.modules,{"trust_voice_ranks":ranking,"trust_voice_signaling":signaling}):
                with self.assertRaises(HTTPException) as e: shop._owner(None)
                self.assertEqual(e.exception.status_code,404)
    def test_isolation(self):
        ranking=types.ModuleType("trust_voice_ranks"); ranking.enabled=lambda: True
        signaling=types.ModuleType("trust_voice_signaling")
        signaling._identity_by_id=lambda _: dict(status="active",email_verified=True)
        with patch.dict("os.environ",{shop.FLAG:"1",shop.PUBLIC:"0","VERIFYD_REWARDS_SHOP_PILOT_IDS":"pilot",
                                      "VERIFYD_REWARDS_SHOP_ADMIN_IDS":"operator"}), patch.dict(
                sys.modules,{"trust_voice_ranks":ranking,"trust_voice_signaling":signaling}), patch.object(shop,"schema"):
            for p,code in [(dict(purpose="safety_apple_review_v1",session_id="s",identity_id="pilot"),403),
                           (dict(purpose="trust_voice_session",identity_id="pilot"),403),
                           (dict(purpose="trust_voice_session",identity_id="other",session_id="s"),403),
                           (dict(purpose="trust_voice_session",identity_id="pilot",session_id="s",demo=True),403)]:
                signaling._verify_token=lambda _:p
                with self.assertRaises(HTTPException) as e: shop._owner("Bearer fake")
                self.assertEqual(e.exception.status_code,code)
            signaling._verify_token=lambda _:dict(purpose="trust_voice_session",identity_id="pilot",session_id="s")
            self.assertEqual(shop._owner("Bearer fake"),"pilot")
            with self.assertRaises(HTTPException): shop._owner("Bearer fake",admin=True)
    def test_source_caps(self):
        self.assertTrue(all(max(d["cost_range_cents"]) < 1000 and d["moq"] <= 10 for sku,d in shop.CATALOG.items() if sku not in shop.PREMIUM_SKUS))
        self.assertEqual(set(shop.PREMIUM_SKUS),{"paddlezlam-pro-set","spikeball-standard-kit"})
        self.assertTrue(all(shop.CATALOG[s]["points"]==10000 for s in shop.PREMIUM_SKUS))
    def test_approved_product_image_uses_fixed_directory_only(self):
        with TemporaryDirectory() as root:
            directory=Path(root)/"rewards-shop"
            directory.mkdir()
            (directory/"approved.jpg").write_bytes(b"fictional test asset")
            (directory/"folder.png").mkdir()
            (directory/"bad.txt").write_bytes(b"not a permitted image name")
            external=Path(root)/"outside.jpg"
            external.write_bytes(b"not in approved images")
            (directory/"external.jpg").symlink_to(external)
            (directory/"internal.jpg").symlink_to(directory/"approved.jpg")
            with patch.object(shop,"_APPROVED_IMAGE_DIR",directory):
                self.assertTrue(shop._approved_image_exists("/static/rewards-shop/approved.jpg"))
                for image in ("/static/rewards-shop/absent.jpg", "/static/rewards-shop/folder.png",
                    "/static/rewards-shop/external.jpg", "/static/rewards-shop/internal.jpg",
                    "/static/rewards-shop/bad.txt", "/static/rewards-shop/../outside.jpg",
                    "/static/rewards-shop/%2e%2e/outside.jpg", str(external), "approved.jpg",
                    "/static/rewards-shop/approved.jpg?x=1"):
                    with self.subTest(image=image):
                        self.assertFalse(shop._approved_image_exists(image))
            with patch.object(shop,"_APPROVED_IMAGE_DIR",Path(root)/"missing"):
                self.assertFalse(shop._approved_image_exists("/static/rewards-shop/approved.jpg"))
    def test_strict_shipping_fingerprint_and_no_address_in_email(self):
        shipping=shop.Shipping(recipient="Fictional Adult",address1="123 Demo Lane",city="Example",state="NY",postal_code="11700")
        with patch.dict(os.environ,{shop.SHIPPING_FLAG:"1",shop.SHIPPING_KEY:Fernet.generate_key().decode()}):
            box=shop.require_fulfillment()
            self.assertEqual(box.decrypt(box.encrypt(shop.shipping_bytes(shipping))),shop.shipping_bytes(shipping))
            first=shop.fingerprint({"notebook":1},shipping)
            self.assertEqual(first,shop.fingerprint({"notebook":1},shipping))
            self.assertNotEqual(first,shop.fingerprint({"notebook":1},shipping.model_copy(update={"city":"Another"})))
            email=shop.alert_message("synthetic-order",[{"name":"Notebook","quantity":1}])
            self.assertEqual(email["to"],["support@vfvid.com"])
            self.assertIn("Notebook",email["text"]);self.assertNotIn("Demo Lane",str(email));self.assertIn("https://vfvid.com/admin",email["text"])
        with patch.dict(os.environ,{shop.SHIPPING_FLAG:"0"}):
            with self.assertRaises(HTTPException):shop.require_fulfillment()
        with self.assertRaises(ValidationError):
            shop.Shipping(recipient="Bad\nHeader",address1="123 Demo Lane",city="Example",state="NY",postal_code="11700")
    def test_verified_awards_deduplicate_and_block_bad_sources(self):
        game_id=str(uuid.uuid4()); assignment="fictional-task"
        def row(challenge,points,kind,evidence):
            return dict(challenge_id=challenge,points=points,kind=kind,evidence_ref=evidence,created_at=datetime.now(timezone.utc))
        data=[
            row("arcade-pattern-beginner",10,"game","arcade-session:"+game_id),
            row("arcade-pattern-beginner",10,"game","arcade-session:"+str(uuid.uuid4())),
            row("arcade-route-beginner",10,"game","arcade-session:"+game_id),
            row("arcade-logic-expert",1000,"game","arcade-session:"+str(uuid.uuid4())),
            row("classroom:"+assignment,5,"challenge","classroom-review:"+assignment+":learner"),
            row("classroom:"+assignment,5,"challenge","classroom-review:"+assignment+":learner"),
            row("classroom:bad",1000,"challenge","classroom-review:bad:learner"),
            row("classroom:wrong",5,"challenge","classroom-review:wrong:other"),
            row("therapy:studio:compass:gentle",10,"challenge","therapy-session:foo:compass"),
            row("homework:k2-math-add",60,"challenge","verified-homework:learner:k2-math-add"),
            row("homework:k2-math-add",60,"challenge","verified-homework:learner:k2-math-add"),
        ]
        class Cursor:
            def execute(self,*args):pass
            def fetchall(self):return data
        result=shop.verified_awards(Cursor(),"learner",None)
        self.assertEqual([r["challenge_id"] for r in result],["arcade-pattern-beginner","classroom:fictional-task","homework:k2-math-add"])
        self.assertEqual(sum(r["points"] for r in result),75)
    def test_therapy_qualification_is_pilot_only(self):
        with patch.dict("os.environ",{shop.THERAPY_CHAMPION_PILOT_FLAG:"0",shop.PUBLIC:"0",
                                     "VERIFYD_REWARDS_SHOP_PILOT_IDS":"adult-test"}):
            self.assertFalse(shop.therapy_champion_pilot_eligible("adult-test"))
            with patch.dict("os.environ",{shop.THERAPY_CHAMPION_PILOT_FLAG:"1"}):
                self.assertTrue(shop.therapy_champion_pilot_eligible("adult-test"))
                self.assertFalse(shop.therapy_champion_pilot_eligible("anyone-else"))
                with patch.dict("os.environ",{shop.PUBLIC:"1"}):
                    self.assertFalse(shop.therapy_champion_pilot_eligible("adult-test"))
    def test_champion_requirements(self):
        self.assertEqual(shop.week_qualification(2,1,0),(True,False))
        self.assertEqual(shop.week_qualification(2,1,1),(True,True))
        self.assertEqual(shop.week_qualification(3,0,0),(True,False))
        self.assertEqual(shop.week_qualification(4,0,0),(True,True))
        self.assertEqual(shop.week_qualification(0,100,100),(False,False))
        self.assertFalse(shop.champion_goals(27,12,0,50000,True)["ready"])
        self.assertFalse(shop.champion_goals(28,11,0,50000,True)["ready"])
        self.assertFalse(shop.champion_goals(28,12,0,9999,True)["ready"])
        self.assertFalse(shop.champion_goals(28,12,0,10000,False)["ready"])
        self.assertTrue(shop.champion_goals(28,12,0,10000,True)["ready"])
        self.assertFalse(shop.champion_goals(28,12,1,50000,True)["ready"])
        self.assertTrue(shop.champion_goals(56,24,1,10000,True)["ready"])
        for lines in [[shop.Line(sku="paddlezlam-pro-set",quantity=2)],
                      [shop.Line(sku="spikeball-standard-kit",quantity=1),shop.Line(sku="pencils",quantity=1)]]:
            with self.assertRaises(HTTPException):shop.normalize(lines)

if __name__=="__main__": unittest.main(verbosity=2)
