import unittest
from contextlib import contextmanager
from unittest.mock import Mock, patch
import json
from fastapi import HTTPException
from trust_voice_school_call_invites import direct_call_readiness

class DirectDashboardReadiness(unittest.TestCase):
    def setUp(self):
        self.cur=Mock()
        self.cur.fetchone.return_value={"registry":"verifyd_school_call_devices"}
        @contextmanager
        def db():
            yield Mock(cursor=Mock(return_value=self.cur))
        self.allowed=self.enterContext(patch("trust_voice_school_call_invites.authorized_call_role",return_value=("admin",True)))
        self.participants=self.enterContext(patch("trust_voice_school_call_invites.check_participants"))
        self.enterContext(patch.dict("sys.modules",{
            "database":Mock(get_db=db),
            "trust_voice_school_broadcasts":Mock(ROLE_SQL="SELECT 1",POLICY_VERSION="test"),
            "trust_voice_group_video":Mock(_configured=Mock(return_value=True)),
            "trust_voice_school_call_delivery":Mock()
        }))
        self.enterContext(patch.dict("os.environ",{"VERIFYD_SAFETY_FCM_PROJECT_ID":"synthetic"}))
    def test_registration_not_delivery_and_excludes_forbidden_peers(self):
        self.cur.fetchall.side_effect=[
            [{"identity_id":"a","kind":"admin","handle":"stafftest"},{"identity_id":"b","kind":"guardian","handle":"blocked"}],
            [{"transport":"fcm"}]]
        self.participants.side_effect=[None]
        response=direct_call_readiness("school","principal")
        body=json.loads(response.body)
        self.assertTrue(body["media_configured"])
        self.assertFalse(body["physical_delivery_verified"])
        self.assertEqual(body["contacts"],[{"handle":"stafftest","role":"admin","native_registered":True,"provider_configuration_present":True}])
        self.assertEqual(response.headers["cache-control"],"no-store")
    def test_nonadministrators_cannot_enumerate_school_contacts(self):
        for kind in ("student","guardian","staff","response"):
            self.allowed.return_value=(kind,False)
            with self.assertRaises(HTTPException) as exc:
                direct_call_readiness("school","identity")
            self.assertEqual(exc.exception.status_code,403)
        self.cur.execute.assert_not_called()
    def test_school_authorization_is_required(self):
        self.allowed.side_effect=HTTPException(403)
        with self.assertRaises(HTTPException):
            direct_call_readiness("school","principal")
        self.cur.execute.assert_not_called()

    def test_missing_registration_table_does_not_create_schema(self):
        self.cur.fetchone.return_value={"registry":None}
        self.cur.fetchall.return_value=[{"identity_id":"a","kind":"admin","handle":"stafftest"}]
        body=json.loads(direct_call_readiness("school","principal").body)
        self.assertFalse(body["contacts"][0]["native_registered"])
        self.assertEqual(self.cur.execute.call_count,2)
        self.assertTrue(all("CREATE" not in args.args[0] for args in self.cur.execute.call_args_list))
