"""No production secrets, no provider API. Synthetic signed handoffs and isolation."""
import base64
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock
from upload_scanner.quarantine_mailbox import Mailbox,Pending,Rejected,object_key
from upload_scanner import quarantine_delegation as d
from upload_scanner import quarantine_queue_candidate as q
from test_quarantine_mailbox import DiskStore

class DelegationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.store=DiskStore(self.root/"store")
        self.request=b"a"*32;self.result=b"b"*32;self.m=Mailbox(self.store,self.request,self.result)
        self.path=self.root/"input";self.path.write_bytes(b"harmless synthetic");
        self.path.chmod(0o600)
        self.rpub=d.public_key(self.request,d.REQUEST_DOMAIN)
        self.spub=d.public_key(self.result,d.RESULT_DOMAIN)
        self.env={"VERIFYD_PRODUCTION_MAILBOX_ENABLED":"1","RENDER_SERVICE_ID":"srv-d6346v1r0fns73ec6ll0",
                  "RENDER_SERVICE_NAME":"verifyd-backend","VERIFYD_PRODUCTION_R2_ACCOUNT_ID":"a"*32,
                  "VERIFYD_PRODUCTION_PRODUCER_ACCESS_KEY":"b"*32,
                  "VERIFYD_PRODUCTION_PRODUCER_SECRET_KEY":"c"*64}
        self.args=dict(job_id="job-synthetic",owner="owner-a@example.invalid",filename="a.txt",suppress_email=False)
        with patch.dict(os.environ,self.env,clear=True):
            self.desc=q.create_delegated_descriptor(self.m,self.path,flow="DOCUMENT",**self.args)
        self.flow,self.job,self.credential=q.parse_delegated_descriptor(self.desc,self.rpub,**self.args)
    def test_exact_read_only_capability(self):
        now=int(self.m.clock())
        _,_,session,derived=d.validate_credential(self.job,self.credential,now=now)
        jwt=base64.b64decode(session).decode()[4:]
        claims=json.loads(d.unb64url(jwt.split(".")[1]))
        self.assertEqual(claims["actions"],["GetObject","HeadObject"])
        self.assertEqual(claims["paths"]["objectPaths"],[object_key(self.job.job_id,"payload"),object_key(self.job.job_id,"result")])
        self.assertEqual(claims["exp"],self.job.expires)
        self.assertNotEqual(derived,self.env["VERIFYD_PRODUCTION_PRODUCER_SECRET_KEY"])
        self.assertNotIn(self.env["VERIFYD_PRODUCTION_PRODUCER_SECRET_KEY"].encode(),self.desc)
    def test_malformed_tampered_or_other_identity(self):
        with self.assertRaises(Rejected):
            q.parse_delegated_descriptor(self.desc,self.rpub,**{**self.args,"owner":"wrong@example.invalid"})
        with self.assertRaises(Rejected):
            q.parse_delegated_descriptor(self.desc.replace(b"DOCUMENT",b"PHOTO"),self.rpub,**self.args)
        with self.assertRaises(Rejected):
            q.parse_delegated_descriptor(self.desc,self.spub,**self.args)
        with self.assertRaises(Rejected):
            d.validate_credential(self.job,self.credential,now=self.job.expires)
    def test_invalid_capability_even_if_resigned(self):
        body=d.open_handoff(self.desc,self.rpub)
        token=base64.b64decode(body["credential"]["session"]).decode()[4:]
        a,b,c=token.split(".");claims=json.loads(d.unb64url(b))
        claims["actions"].append("PutObject")
        body["credential"]["session"]=base64.b64encode(("jwt/"+a+"."+d.b64url(d.canonical(claims))+"."+c).encode()).decode()
        forged=d.sign_handoff(self.request,body)
        with self.assertRaises(Rejected):
            q.parse_delegated_descriptor(forged,self.rpub,**self.args)
    def test_public_verifier_no_secrets_and_legacy_compatibility(self):
        verifier=d.PublicVerifier(self.store,self.spub)
        with self.assertRaises(Pending):verifier.verdict(self.job)
        self.m.scan_one(self.job.job_id,lambda _:"no_detection",scanner_limit=1000)
        self.assertEqual(self.m.verdict(self.job),"no_detection") # existing HMAC stays valid
        self.assertEqual(verifier.verdict(self.job),"no_detection")
        with verifier.verified_snapshot(self.job) as stream:self.assertEqual(stream.read(),self.path.read_bytes())
        legacy=self.m.submit(self.path,authorized_limit=1000)
        self.m.scan_one(legacy.job_id,lambda _:"no_detection",scanner_limit=1000)
        self.assertEqual(self.m.verdict(legacy),"no_detection")
        self.assertEqual(set(json.loads(self.store.path(object_key(legacy.job_id,"result")).read_bytes())),{"body","mac"})
        with self.assertRaises(Rejected):verifier.verdict(legacy)
    def test_tampered_verdict_and_bytes_denied(self):
        self.m.scan_one(self.job.job_id,lambda _:"no_detection",scanner_limit=1000)
        verifier=d.PublicVerifier(self.store,self.spub)
        payload=self.store.path(object_key(self.job.job_id,"payload"))
        payload.write_bytes(b"x"*self.job.size)
        with self.assertRaises(Rejected):
            with verifier.verified_snapshot(self.job):pass
        result=self.store.path(object_key(self.job.job_id,"result"))
        result.write_bytes(result.read_bytes().replace(b"no_detection",b"blocked"))
        with self.assertRaises(Rejected):verifier.verdict(self.job)
    def test_blocked_not_released(self):
        self.m.scan_one(self.job.job_id,lambda _:"blocked",scanner_limit=1000)
        verifier=d.PublicVerifier(self.store,self.spub)
        self.assertEqual(verifier.verdict(self.job),"blocked")
        with self.assertRaises(Rejected):
            with verifier.verified_snapshot(self.job):pass
    def test_queue_capability_never_present_in_rq_args(self):
        import queue_helper as helper
        worker=Mock(__name__="process_document_upload_job");queue=Mock();redis=Mock()
        with patch.dict(os.environ,{**self.env,"VERIFYD_QUEUE_QUARANTINE_DELEGATED":"1","VERIFYD_QUEUE_QUARANTINE_DOCUMENT":"1"},clear=True), \
             patch.object(helper,"_get_redis",return_value=redis),patch.object(helper,"_get_queue",return_value=queue), \
             patch.object(helper,"_try_store_file_in_r2") as stage,patch.object(helper,"_safe_remove"), \
             patch("upload_scanner.quarantine_production_candidate._mailbox",return_value=self.m):
            helper._enqueue_file_job(job_id=self.args["job_id"],raw_path=str(self.path),filename="a.txt",
                                     email=self.args["owner"],worker_func=worker)
            stage.assert_not_called()
            self.assertEqual(queue.enqueue.call_args.args[1],q.DELEGATED_MARKER)
            self.assertEqual(redis.set.call_args.kwargs,{"nx":True,"ex":3600})
            self.assertEqual(redis.set.call_args.args[0],q.descriptor_key(self.args["job_id"]))
            self.assertIsInstance(redis.set.call_args.args[1],bytes)
            self.assertNotIn("session",str(queue.enqueue.call_args))
    def test_public_pins_only_in_consumer(self):
        env={"VERIFYD_QUEUE_QUARANTINE_CONSUMER":"1","RENDER_SERVICE_ID":"srv-d6jnn0ftskes73arldc0",
             "RENDER_SERVICE_NAME":"verifyd-backend worker","VERIFYD_QUEUE_QUARANTINE_REQUEST_PUBLIC_HEX":self.rpub,
             "VERIFYD_QUEUE_QUARANTINE_RESULT_PUBLIC_HEX":self.spub}
        with patch.dict(os.environ,env,clear=True):self.assertEqual(q._delegated_consumer(),(self.rpub,self.spub))
        with patch.dict(os.environ,{**env,"RENDER_SERVICE_NAME":"verifyd-backend-3asv"},clear=True):
            self.assertEqual(q._delegated_consumer(),(self.rpub,self.spub))
        with patch.dict(os.environ,{**env,"RENDER_SERVICE_ID":"srv-unrelated","RENDER_SERVICE_NAME":"verifyd-backend-3asv"},clear=True):
            with self.assertRaises(Rejected):q._delegated_consumer()
        with patch.dict(os.environ,{**env,"RENDER_SERVICE_NAME":"unrelated-worker"},clear=True):
            with self.assertRaises(Rejected):q._delegated_consumer()
        with patch.dict(os.environ,{**env,"VERIFYD_PRODUCTION_PRODUCER_SECRET_KEY":"c"*64},clear=True):
            with self.assertRaises(Rejected):q._delegated_consumer()

if __name__=="__main__":unittest.main()
