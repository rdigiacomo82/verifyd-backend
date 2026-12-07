import unittest
from trust_voice_native_resume import bind, transition
from trust_voice_call_readiness import inspect_route

class NativeResumeProofTests(unittest.TestCase):
    def setUp(self):
        self.ctx = dict(identity_id="a", session_id="s", device_binding="device-a",
                        transport="android_native", connection_id="old")
        self.key = "ab" * 32
        self.call = {"state": "answered", "native_resume_legs": [bind(self.ctx,self.key,100)]}
    def change(self, action="resume", ctx=None, key=None, now=105, auth=True, call=None):
        return transition(self.call if call is None else call,
                          self.ctx if ctx is None else ctx, action, now,
                          self.key if key is None else key, authorization_current=auth)
    def test_resume_fences_old_connection(self):
        new = self.ctx | {"connection_id":"new"}
        resumed = self.change(ctx=new)
        self.assertIsNotNone(resumed)
        self.assertEqual(resumed["native_resume_legs"][0]["connection_id"],"new")
        self.assertEqual(self.call["native_resume_legs"][0]["connection_id"],"old")
        self.assertIsNone(self.change("disconnect",call=resumed))
        self.assertIsNone(self.change("heartbeat",call=resumed))
        self.assertIsNotNone(self.change("heartbeat",ctx=new,call=resumed))
    def test_other_identity_session_device_transport_denied(self):
        for field,value in [("identity_id","other"),("session_id","other"),
                            ("device_binding","other"),("transport","ios_native")]:
            self.assertIsNone(self.change(ctx=self.ctx | {field:value}))
    def test_bad_proof_denied(self):
        for k in ["ab"*31,"ab"*33,"cd"*32,"zz"*32]:
            self.assertIsNone(self.change(key=k))
    def test_unauthorized_denied(self):
        self.assertIsNone(self.change(auth=False))
        self.assertIsNone(transition(self.call,self.ctx,"heartbeat",105))
    def test_expiry_terminal(self):
        self.assertIsNone(self.change(now=120))
        self.assertIsNone(self.change(call=self.call | {"state":"ended"}))
    def test_disconnect_does_not_extend_deadline(self):
        closed=self.change("disconnect",now=119)
        self.assertEqual(closed["native_resume_legs"][0]["deadline"],120)
        self.assertIsNone(self.change(call=closed,now=120))
    def test_ios_same_device_only(self):
        ios=self.ctx | {"transport":"ios_native"}
        call={"state":"answered","native_resume_legs":[bind(ios,self.key,100)]}
        self.assertIsNotNone(self.change(ctx=ios | {"connection_id":"new"},call=call))
        self.assertIsNone(self.change(ctx=ios | {"device_binding":"other"},call=call))
    def test_binding_contains_no_raw_secret(self):
        self.assertNotIn(self.key,str(self.call))
        self.assertIsNone(bind(self.ctx,"123",100))

class ReadinessTests(unittest.TestCase):
    def test_disabled_fail_closed(self):
        self.assertEqual(inspect_route(lambda:False,lambda:True,lambda:True,lambda:[{}])["state"],"disabled")
    def test_not_eligible_does_not_query_registry(self):
        def forbidden(): raise AssertionError("registry read")
        self.assertEqual(inspect_route(lambda:True,lambda:True,lambda:False,forbidden)["state"],"not_eligible")
    def test_configuration_gate(self):
        self.assertEqual(inspect_route(lambda:True,lambda:False,lambda:True,lambda:[{}])["state"],"not_configured")
    def test_no_device(self):
        self.assertEqual(inspect_route(lambda:True,lambda:True,lambda:True,lambda:[])["state"],"no_valid_registration")
    def test_registered_returns_only_count(self):
        result=inspect_route(lambda:True,lambda:True,lambda:True,lambda:[{"secret_token":"not-for-output"}])
        self.assertEqual(result,{"state":"registered","eligible":True,"registration_count":1})
    def test_lookup_error_is_generic(self):
        def failed(): raise RuntimeError("secret-token")
        self.assertEqual(inspect_route(lambda:True,lambda:True,lambda:True,failed),
                         {"state":"lookup_unavailable","eligible":False})
