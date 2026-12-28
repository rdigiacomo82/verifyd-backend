from unittest import TestCase
from paired_media import summarize


class PairedMedia(TestCase):
    def setUp(self):
        self.rows = [dict(kind="video", asset="opaque-"+str(i), truth=t, baseline=t,
                          candidate=p, baseline_ms=10, candidate_ms=i+1)
                     for i,(t,p) in enumerate([("AI","REAL"),("REAL","AI"),
                                                ("REAL","UNDETERMINED"),("AI","AI")])]

    def test_counts(self):
        result = summarize(self.rows)
        self.assertNotIn("opaque-", str(result))
        c = result["video"]["candidate"]
        self.assertEqual((c["real_flagged_ai"], c["ai_called_real"], c["real_undetermined"]), (1,1,1))
        self.assertEqual((c["correct_fraction"], c["median_ms"], c["p95_ms"]), (0.25,2.5,4))
        self.assertEqual(result["video"]["baseline"]["correct_fraction"], 1)

    def test_reject_invalid_pairs(self):
        for rows in ([],self.rows[:1],self.rows * 2):
            with self.assertRaises(ValueError):
                summarize(rows)
        for bad in (dict(truth="unknown"),dict(candidate_ms="NaN"),dict(kind="other"),dict(candidate="")):
            with self.assertRaises(ValueError):
                summarize([dict(self.rows[0], **bad)] + self.rows[1:])
