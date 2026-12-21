import unittest
from unittest.mock import MagicMock, patch
from upload_scanner import legacy_r2_sweep as sweep
from upload_scanner import legacy_r2_audit as audit

class Ledger:
    def __init__(self): self.records={}
    def seen(self,b,k,e,s): return (b,k,e,s) in self.records
    def save(self,b,k,e,s,d,v): self.records[b,k,e,s]=(d,v)

class Sweep(unittest.TestCase):
    def test_sweep_refreshes_greetings_at_playback_freshness_boundary(self):
        connect = MagicMock()
        cursor = connect.return_value.__enter__.return_value.cursor.return_value
        ledger = audit.Ledger(connect)
        cursor.fetchone.return_value = None
        self.assertFalse(ledger.seen(audit.GREETING_BUCKET, audit.GREETING_PREFIX+"synthetic", "v", 4))
        query, args = cursor.execute.call_args.args
        self.assertIn("scan_verdict='blocked_by_policy' OR", query)
        self.assertEqual(args[-1], 18)
        cursor.fetchone.return_value = ("blocked_by_policy",)
        self.assertTrue(ledger.seen(audit.GREETING_BUCKET, audit.GREETING_PREFIX+"synthetic", "v", 4))
        ledger.seen("verifyd-videos", "uploads/synthetic", "v", 4)
        self.assertEqual(cursor.execute.call_args.args[1][-1], 720)

    def test_greeting_prefix_opt_in_only(self):
        import os
        bucket="verifyd-trust-voice-private"
        key="trust-voice/voicemail-greetings/synthetic/greeting.wav"
        with patch.dict(os.environ,{"VERIFYD_LEGACY_R2_GREETING_SWEEP":"0"}):
            self.assertFalse(audit.eligible(bucket,key))
            self.assertTrue(audit.eligible(bucket,"trust-voice/group-video-recordings/synthetic"))
        with patch.dict(os.environ,{"VERIFYD_LEGACY_R2_GREETING_SWEEP":"1"}):
            self.assertTrue(audit.eligible(bucket,key))
            self.assertFalse(audit.eligible("verifyd-videos",key))
            self.assertFalse(audit.eligible(bucket,"trust-voice/other/synthetic"))

    def test_refresh_cycle_is_opt_in_and_only_greetings(self):
        once = MagicMock()
        sweep.run_cycles(once, refresh_greetings=False)
        once.assert_called_once_with(False)
        once.reset_mock()
        sleep = MagicMock(side_effect=[None, RuntimeError("stop fixture")])
        with self.assertRaisesRegex(RuntimeError, "stop fixture"):
            sweep.run_cycles(once, refresh_greetings=True, sleep=sleep)
        self.assertEqual([c.args for c in once.call_args_list], [(False,), (True,)])
        self.assertEqual([c.args for c in sleep.call_args_list], [(21600,), (21600,)])

    def test_refresh_only_lists_greeting_prefix_without_inventory_cap(self):
        client = MagicMock()
        paginator = client.get_paginator.return_value
        paginator.paginate.return_value = [{"Contents": [{"Key": audit.GREETING_PREFIX+"synthetic", "Size": 4, "ETag": "v"}, {"Key": "trust-voice/group-video-recordings/synthetic", "Size": 4, "ETag": "v"}]}]
        with patch.dict("os.environ", {"VERIFYD_LEGACY_R2_GREETING_SWEEP": "1"}):
            self.assertEqual(list(sweep.entries(client, audit.GREETING_BUCKET, prefix=audit.GREETING_PREFIX)), [(audit.GREETING_PREFIX+"synthetic", 4, "v")])
            paginator.paginate.assert_called_once_with(Bucket=audit.GREETING_BUCKET, Prefix=audit.GREETING_PREFIX, PaginationConfig={"PageSize": 1000})
            ledger = Ledger()
            with patch.object(audit, "inspect_object", return_value=("no_detection", "x")) as scan:
                result = sweep.sweep([(object(), "verifyd-videos"), (client, audit.GREETING_BUCKET)], ledger, object(), object(), ready=lambda _: True, sleep=lambda _: None, emit=lambda _: None, greetings_only=True)
            self.assertEqual(result["finished_pass"], 1)
            self.assertEqual(scan.call_count, 1)
            self.assertEqual(len(ledger.records), 1)

    def test_resumable_small_large_and_retry(self):
        ledger=Ledger(); bucket="verifyd-videos"; client=object()
        sizes=[("uploads/old",1,"a"),("uploads/small",2,"b"),
               ("uploads/large",audit.MAX_BYTES+1,"c"),("uploads/bad",audit.LARGE_MAX_BYTES+1,"d")]
        ledger.save(bucket,"uploads/old","a",1,"x","no_detection")
        with patch.object(sweep,"entries",side_effect=lambda *_: iter(sizes)), \
             patch.object(audit,"inspect_object",side_effect=[("unavailable",None),("no_detection","x")]) as small, \
             patch.object(audit,"inspect_large_object",return_value=("blocked_by_policy","y")) as large:
            out=sweep.sweep([(client,bucket)],ledger,object(),object(),ready=lambda _:True,
                             clock=lambda:0,sleep=lambda _:None,emit=lambda _:None)
        self.assertEqual(small.call_count,2)
        self.assertEqual(large.call_count,1)
        self.assertEqual(out["finished_pass"],1)
        self.assertEqual(out["unsupported"],1)
        self.assertEqual(out["last_pass_unresolved"],0)
        self.assertEqual(len(ledger.records),3)

    def test_deadline_and_busy_does_not_scan(self):
        ledger=Ledger()
        with patch.object(sweep,"entries",side_effect=lambda *_: iter([("uploads/a",1,"e")])), \
             patch.object(audit,"inspect_object") as inspect:
            ticks=iter([0,0,2])
            out=sweep.sweep([(object(),"verifyd-videos")],ledger,object(),object(),
                            ready=lambda _:False,clock=lambda:next(ticks),deadline=1,
                            sleep=lambda _:None,emit=lambda _:None)
        self.assertEqual(out["deadline"],1)
        inspect.assert_not_called()

    def test_no_false_positive_after_retries(self):
        ledger=Ledger()
        with patch.object(sweep,"entries",side_effect=lambda *_: iter([("uploads/a",1,"e")])), \
             patch.object(audit,"inspect_object",return_value=("unavailable",None)):
            out=sweep.sweep([(object(),"verifyd-videos")],ledger,object(),object(),
                            ready=lambda _:True,clock=lambda:0,sleep=lambda _:None,emit=lambda _:None)
        self.assertEqual(len(ledger.records),0)
        self.assertEqual(out["retry_limit"],1)
        self.assertEqual(out["last_pass_unresolved"],1)

if __name__=="__main__": unittest.main()
