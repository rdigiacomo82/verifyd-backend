"""No school data, network, database or real LiveKit credentials."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import MagicMock, patch
from uuid import uuid4
from fastapi import HTTPException, FastAPI


def load():
    spec = importlib.util.spec_from_file_location(
        "isolated_school_calls", Path(__file__).with_name("trust_voice_school_call_invites.py"))
    module = importlib.util.module_from_spec(spec)
    policy = SimpleNamespace(AUDIENCES={"admins":{"admin"}}, enabled=lambda *_: True)
    with patch.dict(sys.modules, {"trust_voice_school_live_comms_policy":policy}):
        spec.loader.exec_module(module)
    return module


calls = load()


class DirectSharePolicy(unittest.TestCase):
    def setUp(self):
        self.entry = {"caller":"first", "recipient":"second", "response_room_id":None, "media":"video"}
        self.roles = {"first":"admin", "second":"admin"}
        self.blocked = False
        self.activated = True
        self.in_scope = True
        self.call_id = uuid4()
        self.db = MagicMock()
        self.cur = self.db.return_value.__enter__.return_value.cursor.return_value
        self.cur.fetchone.side_effect = self.lookup
        self.api = MagicMock()
        self.api.AccessToken.return_value.with_identity.return_value.with_grants.return_value.with_ttl.return_value.to_jwt.return_value = "placeholder"
        self.adapters = patch.dict(sys.modules, {
            'database':SimpleNamespace(get_db=self.db),
            'livekit':SimpleNamespace(api=self.api),
            'trust_voice_school_call_delivery':SimpleNamespace(device_identity=lambda s,k:'second'),
            'trust_voice_group_video':SimpleNamespace(_configured=lambda:True, _livekit_url=lambda:'wss://fake.invalid',
                                                       _livekit_key=lambda:'test',_livekit_secret=lambda:'test'),
            'trust_voice_school_broadcasts':SimpleNamespace(role=lambda cur,s,i:(self.roles.get(i),False)),
            'trust_voice_blocking':SimpleNamespace(identities_blocked=lambda a,b:self.blocked),
        })
        self.adapters.start()
        self.addCleanup(self.adapters.stop)
        env = patch.dict("os.environ", {"VERIFYD_SAFETY_TEST_CALL_SCHOOL_IDS":"","VERIFYD_SAFETY_NATIVE_CALLS_ENABLED":"1"})
        env.start()
        self.addCleanup(env.stop)

    def lookup(self):
        sql=self.cur.execute.call_args.args[0]
        if 'SELECT active FROM' in sql:
            return {"active":self.activated}
        if 'SELECT s.audience' in sql:
            return {"audience":"admins"}
        self.assertIn("state='accepted'", sql)
        self.assertIn("school_id=%s",sql)
        self.assertIn("caller=%s OR recipient=%s",sql)
        self.assertIn("expires_at + interval",sql)
        return self.entry if self.in_scope else None

    def check(self, sources, request=True, identity='first'):
        result = calls.media_connection("school-A",self.call_id,identity,screen_share=request)
        self.assertEqual(result.headers["cache-control"], "no-store")
        grant = self.api.VideoGrants.call_args.kwargs
        self.assertEqual(grant['can_publish_sources'],sources)
        self.assertNotIn('screen_share_audio',sources)
        self.assertFalse(grant['can_publish_data'])
        self.assertEqual(grant['room'],calls.media_room_name("school-A",self.call_id,self.entry["response_room_id"]))
        data=json.loads(result.body)
        if request:
            self.assertEqual(data["permissions"]["can_publish_sources"],sources)
            self.assertFalse(data["permissions"]["can_publish_data"])
        else:
            self.assertEqual(set(data),{'participant_token','server_url'})

    def test_opt_in_direct_both_directions(self):
        for identity in ('first','second'):
            self.check(["microphone","camera","screen_share"],identity=identity)

    def test_device_session(self):
        identity=calls.call_actor('school-A',None,None,'test-device')
        self.check(["microphone","camera","screen_share"],identity=identity)

    def test_no_opt_in(self):
        self.check(["microphone","camera"],False)

    def test_emergency_response_room(self):
        self.entry['response_room_id']='room-A'
        self.check(["microphone","camera"])

    def test_audio(self):
        self.entry["media"]="audio"
        self.check(["microphone"])
        self.check(["microphone"],False)

    def denied(self):
        with self.assertRaises(HTTPException):
            calls.media_connection("school-A",self.call_id,"first",screen_share=True)
        self.api.VideoGrants.assert_not_called()

    def test_each_member_requires_current_admin(self):
        for who in ('first','second'):
            for role in ('response','staff','student','guardian',None):
                with self.subTest(role=role,who=who):
                    self.roles[who]=role
                    self.denied()
                    self.roles[who]='admin'

    def test_inactive_school(self):
        self.activated=False
        self.denied()

    def test_blocked(self):
        self.blocked=True
        self.denied()

    def test_nonmember_or_inactive_call(self):
        self.in_scope=False
        self.denied()

    def test_query_contract(self):
        app=FastAPI()
        app.include_router(calls.router)
        route=app.openapi()['paths']['/schools/{school}/calls/{call_id}/media/connection']['post']
        query=next(p for p in route['parameters'] if p['name']=='screen_share')
        self.assertEqual(query['in'],'query')
        self.assertFalse(query['required'])
        self.assertFalse(query['schema']['default'])

if __name__=='__main__':
    unittest.main()
