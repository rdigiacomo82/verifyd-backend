"""Configuration and gate regression tests only; never connects to real R2."""
import os
import unittest
from unittest.mock import patch,Mock
from fastapi import HTTPException
import upload_scan_gate as gate
from upload_scanner.quarantine_mailbox import R2ValidationStore,R2ProductionStore,BUCKET,PRODUCTION_BUCKET,Rejected
from upload_scanner import quarantine_production_candidate as prod
import hashlib

class ProductionCandidateTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        env=patch.dict(os.environ,{},clear=True)
        env.start();self.addCleanup(env.stop)

    def test_fixed_buckets_are_distinct(self):
        self.assertEqual(R2ValidationStore.bucket,BUCKET)
        self.assertEqual(R2ProductionStore.bucket,PRODUCTION_BUCKET)
        self.assertNotEqual(PRODUCTION_BUCKET,BUCKET)

    def test_production_role_secrets_not_available_on_staging_or_unconfigured(self):
        for name in ("verifyd-upload-scanner-staging","verifyd-upload-producer-staging","verifyd-backend"):
            with patch.dict(os.environ,{"RENDER_SERVICE_NAME":name}):
                with self.assertRaises(Rejected): prod._mailbox("producer")
        with patch.dict(os.environ,{"RENDER_SERVICE_NAME":"verifyd-backend",
             "RENDER_SERVICE_ID":"srv-d6346v1r0fns73ec6ll0",
             "VERIFYD_PRODUCTION_MAILBOX_ENABLED":"1","VERIFYD_PRODUCTION_SCANNER_ACCESS_KEY":"not-a-secret"}):
            with self.assertRaises(Rejected): prod._mailbox("producer")

    def test_converted_scanner_accepts_preserved_name_only_with_exact_service_id(self):
        config={"RENDER_SERVICE_ID":"srv-dcjhdh2fngtc73drfca0",
                "VERIFYD_PRODUCTION_MAILBOX_ENABLED":"1",
                "VERIFYD_PRODUCTION_MAILBOX_REQUEST_KEY_HEX":"a"*64,
                "VERIFYD_PRODUCTION_MAILBOX_RESULT_KEY_HEX":"b"*64,
                "VERIFYD_PRODUCTION_R2_ACCOUNT_ID":"c"*32,
                "VERIFYD_PRODUCTION_SCANNER_ACCESS_KEY":"test-only-key",
                "VERIFYD_PRODUCTION_SCANNER_SECRET_KEY":"test-only-secret"}
        with patch.dict(os.environ,config), patch.object(prod,"R2ProductionStore",return_value=Mock()) as factory:
            for name in ("verifyd-upload-scanner-production","verifyd-upload-scanner-staging"):
                with patch.dict(os.environ,{"RENDER_SERVICE_NAME":name}):
                    self.assertTrue(prod._mailbox("scanner"))
                    for bad in ({"RENDER_SERVICE_ID":"wrong-service"},
                                {"VERIFYD_PRODUCTION_MAILBOX_ENABLED":"0"},
                                {"VERIFYD_VALIDATION_SCANNER_ACCESS_KEY":"test-only"},
                                {"VERIFYD_PRODUCTION_PRODUCER_ACCESS_KEY":"test-only"},
                                {"VERIFYD_PRODUCTION_MAILBOX_RESULT_KEY_HEX":"a"*64}):
                        with patch.dict(os.environ,bad):
                            with self.assertRaises(Rejected): prod._mailbox("scanner")
            self.assertEqual(factory.call_count,2)

    def test_only_reviewed_lanes_and_existing_maxima(self):
        transport=Mock(return_value={"status":"no_detection"})
        for flow,limit in prod.ELIGIBLE_LIMITS.items():
            self.assertTrue(prod.scan_for_flow(flow,b"x"*limit,transport=transport))
            with self.assertRaises(Rejected):prod.scan_for_flow(flow,b"x"*(limit+1),transport=transport)
        for flow in gate.FLOWS-set(prod.ELIGIBLE_LIMITS):
            with self.assertRaises(Rejected):prod.scan_for_flow(flow,b"benign",transport=transport)
        self.assertEqual(transport.call_count,len(prod.ELIGIBLE_LIMITS))

    def test_direct_circle_attachment_capacity_preserves_default_limit(self):
        self.assertGreaterEqual(prod.ELIGIBLE_LIMITS["CIRCLE_ATTACHMENT"],25*1024*1024)
        self.assertEqual(prod.ELIGIBLE_LIMITS["CIRCLE_ATTACHMENT"],prod.ENGINE_LIMIT)
        self.assertEqual(prod.ENGINE_LIMIT,gate.MAX_BYTES)

    def test_cleanup_deletes_only_exact_production_copy_keys(self):
        from unittest.mock import call
        store=object.__new__(R2ProductionStore)
        store._cleanup_client=Mock()
        with self.assertRaises(Rejected):
            store.cleanup_completed_job("../another-object")
        store._cleanup_client.delete_object.assert_not_called()
        job="a"*32
        store.cleanup_completed_job(job)
        self.assertEqual(store._cleanup_client.delete_object.call_args_list,
            [call(Bucket=PRODUCTION_BUCKET, Key="mailbox-v1/"+kind+"/"+job)
             for kind in ("request","payload","result")])

    async def test_production_gate_disabled_is_no_io_and_active_checks_exact_verdict(self):
        payload=b"synthetic"
        with patch.dict(os.environ,{"VERIFYD_UPLOAD_SCANNER_TRANSPORT":"r2_production"}):
            with patch.object(prod,"scan_for_flow",return_value={
              "status":"no_detection","sha256":hashlib.sha256(payload).hexdigest(),"byte_size":len(payload)}) as bridge:
                self.assertFalse(await gate.require_bytes_scan("PROFILE_MEDIA",payload))
                bridge.assert_not_called()
                os.environ["VERIFYD_UPLOAD_SCAN_PROFILE_MEDIA"]="1"
                self.assertTrue(await gate.require_bytes_scan("PROFILE_MEDIA",payload))
                bridge.assert_called_once_with("PROFILE_MEDIA",payload)
                bridge.return_value={"status":"no_detection","sha256":"0"*64,"byte_size":len(payload)}
                with self.assertRaises(HTTPException) as cm:
                    await gate.require_bytes_scan("PROFILE_MEDIA",payload)
                self.assertEqual(cm.exception.status_code,503)

if __name__=="__main__":
    unittest.main()
