"""Offline timing, encoder isolation and model scheduling regressions."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import video_cert
import video_review
from video_pending import PendingPreview


class PrivatePreview(unittest.TestCase):
    def setUp(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = str(folder / "source.mp4")
        Path(self.source).write_bytes(b"synthetic")
        self.out = folder / "authorized.mp4"
        self.logo = folder / "logo.png"
        self.logo.write_bytes(b"fixture")
        self.job = SimpleNamespace(id="one", func_name="worker.process_upload_job")
        self.enterContext(patch.dict(sys.modules, rq=SimpleNamespace(get_current_job=lambda:self.job)))
        self.enterContext(patch.dict(os.environ, VERIFYD_VIDEO_CPU_PENDING="1"))
        self.key = video_cert.probe_key(self.source)
        token = video_cert._offset.set((self.key, 3, True))
        self.addCleanup(video_cert._offset.reset, token)
        self.launch = self.enterContext(patch.object(subprocess, "Popen"))
        self.proc = self.launch.return_value
        self.proc.poll.return_value = None
        self.proc.wait.return_value = 0
        self.encoder = Mock(side_effect=self.encode)
        self.enterContext(patch.dict(sys.modules, video=SimpleNamespace(stamp_video=self.encoder)))

    def encode(self, path, dest, job_id, *, preview, pending):
        self.assertEqual((path,dest,job_id,preview), (self.source,"","one",True))
        self.assertEqual(video_cert.take_preview_plan(path), (3,True))
        pending.launch(["ffmpeg","-i",path,"-i",str(self.logo),"-filter_complex","old",dest],
                       "phone", str(self.logo))
        pending.scratch.write(b"encoded")
        pending.scratch.flush()

    def create(self, scores=(24,19), frames=12, hybrid=False):
        draft = PendingPreview(self.source, "one")
        self.addCleanup(draft.close)
        draft.arm(scores, frames, hybrid)
        draft.start()
        return draft

    def test_no_work_for_unsupported_or_ineligible_jobs(self):
        for args in [([35,5],), ([62],6), ([10,22],11), ([19,22],12,True)]:
            self.create(*args)
        with patch.dict(os.environ, VERIFYD_VIDEO_CPU_PENDING="0"):
            self.create()
        self.job.id = "different"
        self.create()
        self.job.id = "one"
        Path(self.source).write_bytes(b"changed")
        self.create()
        self.encoder.assert_not_called()
        self.launch.assert_not_called()

    def test_private_until_final_authorization_and_validate_every_output(self):
        for label,certify in [("AI",False), ("AI",True), ("UNDETERMINED",False), ("REAL",False)]:
            draft = self.create()
            fd = draft.scratch
            self.assertEqual(os.fstat(fd.fileno()).st_nlink, 0)
            draft.start()
            self.assertFalse(draft.finish(self.out,label=label,certify=certify))
            self.assertTrue(fd.closed)
            self.assertFalse(self.out.exists())
        self.assertEqual(self.launch.call_count, 4)
        self.assertEqual(self.proc.kill.call_count, 4)
        args = self.launch.call_args
        self.assertEqual(len(args.kwargs["pass_fds"]), 2)
        self.assertTrue(args.args[0][-1].startswith("/proc/self/fd/"))
        for ok in (None,False,True):
            draft = self.create()
            self.assertFalse(self.out.exists())
            with patch.object(video_cert, "preview_packet_status", return_value=ok) as check:
                self.assertEqual(draft.finish(self.out,label="REAL",certify=True), ok is True)
                check.assert_called_once()
                self.assertFalse(Path(check.call_args.args[0]).exists())
        self.assertEqual(self.out.read_bytes(), b"encoded")
        self.assertEqual(self.out.stat().st_mode & 0o077, 0)
        self.assertEqual(video_cert.take_preview_plan(self.source), (3,True))

    def test_changed_input_and_failed_encoder_never_publish(self):
        self.proc.wait.side_effect = [subprocess.TimeoutExpired("encoder",30),0]
        self.assertFalse(self.create().finish(self.out,label="REAL",certify=True))
        self.proc.wait.side_effect = None
        self.proc.wait.return_value = 2
        self.assertFalse(self.create().finish(self.out,label="REAL",certify=True))
        self.proc.wait.return_value = 0
        draft = self.create()
        Path(self.source).write_bytes(b"changed")
        with self.assertRaises(ValueError):
            draft.finish(self.out,label="REAL",certify=True)
        self.assertFalse(self.out.exists())

    def test_only_final_request_starts_one_process(self):
        import urllib.request
        draft = PendingPreview(self.source,"one")
        self.addCleanup(draft.close)
        draft.arm([24,19],12,False)
        client = Mock()
        client.post.return_value = SimpleNamespace(status_code=200,content=b"ok")
        review = video_review.UploadReview(True,client,draft)
        req = urllib.request.Request(video_review._ENDPOINT, b"{}")
        for stage in ("audio","mini","full","full"):
            self.assertEqual(video_review.read_review(req,timeout=15,review=review,stage=stage),b"ok")
            self.assertEqual(self.launch.call_count,int(stage == "full"))
        self.assertEqual(client.post.call_count,4)


class VisualChecks(unittest.TestCase):
    def setUp(self):
        try:
            import dinov2_detector as d
        except ModuleNotFoundError as e:
            if e.name == "numpy":
                self.skipTest("worker dependencies")
            raise
        self.d = d
        self.frames = list(range(8))
        self.good = dict(patch_var=.25,cls_patch_sim=.52,cls_consistency=.9,n_frames=8)
        torch = Mock(float32="fp32")
        torch.get_num_threads.return_value = 8
        self.events = []
        torch.set_num_threads.side_effect = self.events.append
        self.enterContext(patch.dict(sys.modules, torch=torch))
        model = SimpleNamespace(training=False,device=SimpleNamespace(type="cpu"),dtype="fp32")
        self.enterContext(patch.object(d, "_dino_model", model))
        self.enterContext(patch("video_cpu.tune_upload",return_value=True))

    def test_threshold_incomplete_or_invalid_rescores_at_original_setting(self):
        for case in ({},dict(patch_var=.06),dict(cls_patch_sim=.3799),
                     dict(cls_consistency=.969259),dict(n_frames=7),dict(patch_var=float("nan"))):
            self.events.clear()
            with patch.object(self.d,"_extract_features",side_effect=[dict(self.good,**case),self.good]) as run:
                self.assertEqual(self.d._upload_features(self.frames),self.good)
                self.assertEqual(self.events,[1,8])
                self.assertEqual(run.call_count,2 if case else 1)
                self.assertTrue(all(c.args[0] is self.frames for c in run.call_args_list))

    def test_no_scoring_difference_and_diagnostic_retained_for_other_paths(self):
        with patch.multiple(self.d,_load_model=lambda: True,
                _extract_frames=Mock(return_value=self.frames), _extract_features=Mock(return_value=self.good),
                _restrav_shadow_enabled=lambda: True, _shadow_geometry=Mock(return_value=None)), \
                patch.object(self.d,"_extract_restrav_frames",return_value=[]) as extra:
            a=self.d.analyze_dinov2("clip")
            extra.assert_called_once()
            b=self.d.analyze_dinov2("clip",canonical_clip=True)
            extra.assert_called_once()
            self.assertEqual(a[0],b[0])
            for k in ("available","dino_score","patch_var","cls_patch_sim","cls_consistency"):
                self.assertEqual(a[1][k],b[1][k])
            self.assertFalse(b[1]["restrav_shadow_enabled"])


class SmallScan(unittest.TestCase):
    def test_earlier_verdict_with_no_extra_requests_or_relaxed_checks(self):
        from upload_scanner.extended_path_gate import inspect, Pending
        def once(status, enabled, ready, changed=False):
            box = Mock()
            now=[0.0]
            reads=[]
            def check(job):
                reads.append(round(now[0],3))
                if now[0] < ready:
                    raise Pending()
                return status
            box.verdict.side_effect=check
            with tempfile.NamedTemporaryFile() as f, patch.dict(os.environ,VERIFYD_VIDEO_SMALL_POLL=enabled):
                f.truncate(262064)
                digest=hashlib.file_digest(f,"sha256").hexdigest()
                box.submit.return_value=SimpleNamespace(job_id="id",size=262064,sha256=digest)
                if changed:
                    f.seek(0)
                    f.write(b"x")
                    f.flush()
                result=inspect(f.name,mailbox_factory=lambda:box,clock=lambda:now[0],
                               sleep=lambda n:now.__setitem__(0,now[0]+n),video=True)
            return result,reads
        for status in ("no_detection","blocked"):
            self.assertEqual(once(status,"0",2.49),(status,[0,2,4]))
            self.assertEqual(once(status,"1",2.49),(status,[1.55,2.65]))
            self.assertEqual(once(status,"1",3.9),(status,[1.55,2.65,4]))
        with self.assertRaises(ValueError):
            once("no_detection","1",1.2,True)
        with self.assertRaises(ValueError):
            once("unknown","1",2.3)
