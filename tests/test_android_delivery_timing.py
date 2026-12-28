from unittest import TestCase
from unittest.mock import patch
import secrets
import os
from fastapi import FastAPI
from fastapi.testclient import TestClient
import android_delivery_timing as timing


class TimingTests(TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ,VERIFYD_NATIVE_CALL_TOKEN_ENCRYPTION_KEY=secrets.token_hex(32)))
        app=FastAPI()
        app.include_router(timing.router,prefix="/trust-voice")
        self.client=self.enterContext(TestClient(app))
        self.sample=dict(build=28,received_ms=1800000017600,sent_ms=1800000000000,
                         priority=1,original=1,locked=True,idle=True,restricted=False)
        self.ticket=timing.timed_data({},"T")["delivery_timing"]

    def post(self,ticket,**extra):
        return self.client.post("/trust-voice/android-delivery-timing",
            headers={"X-Delivery-Timing":ticket},json={**self.sample,**extra})

    def test_delivery_late_stages_and_retry(self):
        with self.assertLogs(timing.log,level='INFO') as entries:
            self.assertEqual(self.post(self.ticket).status_code,204)
            for _ in range(2):
                self.assertEqual(self.post(self.ticket,ringing_ms=13,posted_ms=49).status_code,204)
        self.assertEqual(len(entries.output),2)
        self.assertIn('"ringing_ms":13',entries.output[-1])
        self.assertNotIn(self.ticket,repr(entries.output))

    def test_scopes_and_privacy(self):
        for kind,app in timing.APPS.items():
            with self.assertLogs(timing.log,level="INFO") as logs:
                base={"name":"never-print","school":"private-fixture"}
                d=timing.timed_data(base,kind)
                self.assertNotIn("delivery_timing",base)
                timing.provider_result(d,200)
                ticket=d['delivery_timing']
                self.assertEqual(self.post(ticket,posted_ms=0).status_code,204)
            self.assertEqual(len(logs.output),3)
            for line in logs.output:
                self.assertIn("app="+app,line)
                self.assertIn(ticket.split('.')[2],line)
                self.assertNotIn(ticket,line)
                self.assertNotIn("never-print",line)
                self.assertNotIn("private-fixture",line)

    def test_invalid_expired_and_tampered(self):
        for bad in ["", "random", "C"+self.ticket[1:]]:
            self.assertEqual(self.post(bad).status_code,401)
        with patch.object(timing.time,"time",return_value=int(self.ticket.split('.')[1])/1000+200):
            self.assertEqual(self.post(self.ticket).status_code,401)

    def test_reject_invalid_fields(self):
        for fields in [dict(handle="private"),dict(locked="yes"),dict(played=True),dict(posted_ms=-1),dict(priority=7),dict(ringing_ms=45001)]:
            self.assertEqual(self.post(self.ticket,**fields).status_code,422)

    def test_timing_unavailable_does_not_block_push(self):
        with patch.dict(os.environ,VERIFYD_NATIVE_CALL_TOKEN_ENCRYPTION_KEY=''):
            self.assertEqual(timing.timed_data({"type":"urgent"},"A"),{"type":"urgent"})
