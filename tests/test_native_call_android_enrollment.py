"""Test authenticated bridge contract; synthetic keys only, no provider traffic."""
import base64
import os
import unittest
from unittest.mock import MagicMock, patch
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from fastapi import FastAPI
from fastapi.testclient import TestClient
import trust_voice_android_calls as android
import trust_voice_android_enrollment as bridge

def b64(data): return base64.urlsafe_b64encode(data).decode().rstrip("=")

class BridgeTests(unittest.TestCase):
    def setUp(self):
        app=FastAPI()
        app.include_router(android.router)
        self.client=TestClient(app)
        self.base="/trust-voice/native-bridge/android/intents"
        self.env={"VERIFYD_TRUST_VOICE_SIGNALING_ENABLED":"1",
                  "VERIFYD_ANDROID_CALLS_ENABLED":"1",
                  "VERIFYD_ANDROID_CALLS_VERIFIED_BRIDGE_ENABLED":"1",
                  "VERIFYD_ANDROID_CALLS_ALL_OPTED_IN_ENABLED":"1"}
        self.private=ec.generate_private_key(ec.SECP256R1())
        der=self.private.public_key().public_bytes(serialization.Encoding.DER,serialization.PublicFormat.SubjectPublicKeyInfo)
        self.body={"installation_id":"00000000-0000-4000-8000-000000000001",
                   "package_name":"com.verifyd.circle","public_key_spki_b64":b64(der),"opted_in":True}
        self.db=MagicMock()
        self.cur=self.db.return_value.__enter__.return_value.cursor.return_value
        self.headers={"Origin":"https://vfvid.com","Authorization":"Bearer synthetic"}
    def signed(self):
        data=self.body|{"intent_id":"nbi_"+"a"*32,"challenge":"b"*43,"fcm_token":"c"*120}
        _,digest=bridge._key(data["public_key_spki_b64"])
        canonical="\n".join([bridge.SCHEMA,data["intent_id"],data["challenge"],data["installation_id"],
                            data["package_name"],digest,bridge._digest(data["fcm_token"])])
        return data|{"signature_b64":b64(self.private.sign(canonical.encode("ascii"),ec.ECDSA(hashes.SHA256())))}
    def test_default_off(self):
        with patch.dict(os.environ, self.env|{"VERIFYD_ANDROID_CALLS_VERIFIED_BRIDGE_ENABLED":"0"},clear=True):
            self.assertEqual(self.client.post(self.base,json=self.body,headers=self.headers).status_code,404)
    def test_issue_requires_origin_and_persistent_session(self):
        with patch.dict(os.environ,self.env,clear=True),patch.object(android,"configured",return_value=True),patch.object(android,"_auth",return_value=({"id":"id"},{"purpose":"trust_voice_session"})):
            self.assertEqual(self.client.post(self.base,json=self.body,headers=self.headers|{"Origin":"https://example.com"}).status_code,403)
            self.assertEqual(self.client.post(self.base,json=self.body,headers=self.headers).status_code,401)
    def test_issue_digests_challenge_and_requires_live_session(self):
        self.cur.fetchone.return_value=(1,)
        with patch.dict(os.environ,self.env,clear=True),patch.object(android,"configured",return_value=True),patch.object(android,"_auth",return_value=({"id":"id"},{"purpose":"trust_voice_session","session_id":"session"})),patch.object(android,"ensure_schema"),patch.object(bridge,"get_db",self.db):
            r=self.client.post(self.base,json=self.body,headers=self.headers)
        self.assertEqual(r.status_code,200)
        self.assertEqual(r.headers["cache-control"],"no-store")
        data=r.json()
        self.assertEqual(data["expires_in_seconds"],90)
        self.assertNotIn(data["challenge"],str(self.cur.execute.call_args_list))
        self.assertIn(bridge._digest(data["challenge"]),str(self.cur.execute.call_args_list))
    def test_modified_fcm_or_challenge_rejected_before_db(self):
        data=self.signed()
        with patch.dict(os.environ,self.env,clear=True),patch.object(android,"configured",return_value=True),patch.object(bridge,"get_db") as db:
            for bad in [data|{"fcm_token":"d"*120},data|{"challenge":"e"*43}]:
                self.assertEqual(self.client.post(self.base+"/redeem",json=bad).status_code,401)
            db.assert_not_called()
    def test_redeem_once_and_bound_to_server_identity(self):
        self.cur.fetchone.side_effect=[{"identity_id":"id","session_id":"session"},{"session_id":"session"},{"handle_lower":"owner"},None]
        with patch.dict(os.environ,self.env,clear=True),patch.object(android,"configured",return_value=True),patch.object(android,"ensure_schema"),patch.object(bridge,"get_db",self.db),patch.object(android,"_write_device") as write:
            r=self.client.post(self.base+"/redeem",json=self.signed())
            replay=self.client.post(self.base+"/redeem",json=self.signed())
        self.assertEqual(r.status_code,200)
        self.assertEqual(replay.status_code,401)
        self.assertEqual(r.headers["cache-control"],"no-store")
        write.assert_called_once()
        self.assertEqual(write.call_args.args[2:4],("id","session"))
        self.assertEqual(write.call_args.args[4],android._digest(r.json()["device_token"]))
    def test_wrong_key_or_package_rejected(self):
        with patch.dict(os.environ,self.env,clear=True),patch.object(android,"configured",return_value=True):
            data=self.signed()
            other=ec.generate_private_key(ec.SECP256R1()).public_key().public_bytes(serialization.Encoding.DER,serialization.PublicFormat.SubjectPublicKeyInfo)
            self.assertEqual(self.client.post(self.base+"/redeem",json=data|{"public_key_spki_b64":b64(other)}).status_code,401)
            self.assertEqual(self.client.post(self.base+"/redeem",json=data|{"package_name":"com.verifyd.circle.pilot.dev"}).status_code,422)

    def test_status_is_session_installation_and_key_bound(self):
        self.cur.fetchone.return_value={"fcm_token_invalidated_at":None}
        with patch.dict(os.environ,self.env,clear=True),patch.object(android,"configured",return_value=True),patch.object(android,"_auth",return_value=({"id":"id"},{"purpose":"trust_voice_session","session_id":"session"})),patch.object(android,"ensure_schema"),patch.object(bridge,"get_db",self.db):
            r=self.client.post("/trust-voice/native-bridge/android/status",json=self.body,headers=self.headers)
            self.assertEqual(r.status_code,200)
            self.assertEqual(r.json(),{"schema":bridge.SCHEMA,"registered":True,"token_not_invalidated":True,"physical_ringing_verified":False})
            sql,args=self.cur.execute.call_args.args
            self.assertIn("s.revoked_at IS NULL",sql)
            self.assertEqual(args[2:4],("id","session"))
            self.assertEqual(args[4],bridge._key(self.body["public_key_spki_b64"])[1])
            self.cur.fetchone.return_value=None
            self.assertFalse(self.client.post("/trust-voice/native-bridge/android/status",json=self.body,headers=self.headers).json()["registered"])
            self.assertEqual(self.client.post("/trust-voice/native-bridge/android/status",json=self.body,headers=self.headers|{"Origin":"https://evil.example"}).status_code,403)
    def test_cancel_is_scoped_to_current_session_and_key(self):
        with patch.dict(os.environ,self.env,clear=True),patch.object(android,"configured",return_value=True),patch.object(android,"_auth",return_value=({"id":"id"},{"purpose":"trust_voice_session","session_id":"session"})),patch.object(android,"ensure_schema"),patch.object(bridge,"get_db",self.db):
            r=self.client.post("/trust-voice/native-bridge/android/cancel",json=self.body,headers=self.headers)
            self.assertEqual(r.status_code,200)
            sql,args=self.cur.execute.call_args.args
            self.assertIn("DELETE FROM verifyd_android_bridge_intents",sql)
            self.assertEqual(args[:2],("session","id"))
