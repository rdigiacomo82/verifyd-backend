"""Synthetic owner-bound deferred intake tests; no production secrets or data."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from upload_scanner.quarantine_mailbox import Mailbox, Rejected
from upload_scanner import quarantine_queue_candidate as q
from test_quarantine_mailbox import DiskStore

class QueueCandidateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.store = DiskStore(root / "store")
        self.m = Mailbox(self.store, b"a"*32, b"b"*32)
        self.path = root / "arg"
        self.path.write_bytes(b"synthetic file")
        self.path.chmod(0o600)
        self.args = dict(job_id="job-synthetic", owner="owner-a@example.invalid",
                         filename="synthetic.txt", suppress_email=False)
        self.descriptor = q.make_handoff(self.m, self.path, flow="DOCUMENT", **self.args)
        _, self.job = q.verify_handoff(self.m, self.descriptor, **self.args)

    def test_disabled_is_default_and_unsupported_routes_never_selected(self):
        with patch.dict("os.environ", {}, clear=True):
            for name in q.FUNCTIONS.values():
                self.assertIsNone(q.selected(name))
            self.assertIsNone(q.selected("process_upload_job"))
        with patch.dict("os.environ", {"VERIFYD_QUEUE_QUARANTINE_DOCUMENT":"1"}, clear=True):
            self.assertEqual(q.selected("process_document_upload_job"), "DOCUMENT")
            self.assertIsNone(q.selected("process_photo_upload_job"))

    def test_every_queue_scope_field_bound(self):
        for key, value in (("owner","other@example.invalid"), ("job_id","different-job"),
                           ("filename","different.txt"), ("suppress_email",True)):
            args = {**self.args, key:value}
            with self.assertRaises(Rejected):
                q.verify_handoff(self.m, self.descriptor, **args)
        with self.assertRaises(Rejected):
            q.verify_handoff(self.m, self.descriptor.replace("DOCUMENT","PHOTO"), **self.args)

    def test_no_release_when_pending_or_blocked(self):
        stage = Mock()
        with self.assertRaises(Rejected):
            q.prepare_existing_reference(self.m, self.descriptor, **self.args,stage=stage,
                                         wait=Mock(side_effect=Rejected("pending")))
        stage.assert_not_called()
        self.m.scan_one(self.job.job_id, lambda path:"blocked",scanner_limit=1024)
        with self.assertRaises(Rejected):
            q.prepare_existing_reference(self.m, self.descriptor, **self.args,stage=stage)
        stage.assert_not_called()

    def test_clean_only_exact_bytes_staged(self):
        self.m.scan_one(self.job.job_id, lambda path:"no_detection",scanner_limit=1024)
        captured=[]
        def stage(job_id,path,filename):
            captured.append((job_id,Path(path).read_bytes(),filename))
            self.assertEqual(Path(path).stat().st_mode & 0o077,0)
            return "existing-private-object"
        flow,ref,job = q.prepare_existing_reference(self.m,self.descriptor,
                           **self.args,stage=stage)
        self.assertEqual((flow,ref,job),("DOCUMENT","r2:existing-private-object",self.job))
        self.assertEqual(captured,[(self.args["job_id"],self.path.read_bytes(),self.args["filename"])])

    def test_queue_helper_disabled_preserves_original_storage_and_job(self):
        import queue_helper as helper
        worker=Mock(__name__="process_document_upload_job")
        queue=Mock()
        with patch.dict("os.environ",{},clear=True), patch.object(helper,"_get_redis"), \
             patch.object(helper,"_get_queue",return_value=queue), \
             patch.object(helper,"_try_store_file_in_r2",return_value="legacy-key") as stage, \
             patch.object(helper,"_safe_remove"), patch("upload_scanner.quarantine_production_candidate._mailbox") as scanner:
            helper._enqueue_file_job(job_id="job-synthetic",raw_path=str(self.path),
                filename="synthetic.txt",email="owner-a@example.invalid",worker_func=worker)
            scanner.assert_not_called()
            stage.assert_called_once()
            self.assertEqual(queue.enqueue.call_args.args[:4],
                     (worker,"r2:legacy-key","synthetic.txt","owner-a@example.invalid"))

    def test_queue_helper_selected_without_delegation_fails_closed(self):
        import queue_helper as helper
        worker=Mock(__name__="process_document_upload_job")
        queue=Mock()
        with patch.dict("os.environ",{"VERIFYD_QUEUE_QUARANTINE_DOCUMENT":"1"},clear=True), \
             patch.object(helper,"_get_redis"), patch.object(helper,"_get_queue",return_value=queue), \
             patch.object(helper,"_try_store_file_in_r2") as stage, patch.object(helper,"_safe_remove"), \
             patch("upload_scanner.quarantine_production_candidate._mailbox") as mailbox:
            with self.assertRaises(Rejected):
                helper._enqueue_file_job(job_id="job-synthetic",raw_path=str(self.path),
                    filename="synthetic.txt",email="owner-a@example.invalid",worker_func=worker)
            stage.assert_not_called()
            mailbox.assert_not_called()
            queue.enqueue.assert_not_called()

    def test_large_scanner_ceiling_and_fixed_limits(self):
        from upload_scanner.service import scan_file_large
        import subprocess
        path=Path(self.temp.name)/"large"
        with path.open("wb") as f:f.truncate(500*1024*1024+1)
        with patch("upload_scanner.service.subprocess.run") as run:
            self.assertEqual(scan_file_large(path),"inconclusive")
            run.assert_not_called()
        with path.open("wb") as f:f.truncate(500*1024*1024)
        with patch("upload_scanner.service.subprocess.run",return_value=subprocess.CompletedProcess([],0)) as run:
            self.assertEqual(scan_file_large(path),"no_detection")
            self.assertIn("--max-filesize=512M",run.call_args.args[0])
            self.assertIn("--alert-exceeds-max=yes",run.call_args.args[0])
            self.assertEqual(run.call_args.kwargs["timeout"],240)

    def test_higher_entitlements_excluded(self):
        self.assertEqual(q.LIMITS["AUDIO"],500*1024*1024)
        for flow in ("VIDEO","DOCS_BULK","WIDGET_VIDEO"):
            with self.assertRaises(Rejected):
                q.make_handoff(self.m,self.path,flow=flow,**self.args)

if __name__ == "__main__":
    unittest.main()
