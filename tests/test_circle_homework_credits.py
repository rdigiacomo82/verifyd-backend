"""Calendar invariants shared by the rank, homework and Shop producers."""
import unittest
from datetime import date, timedelta

from trust_point_credits import installments


class WeekdayCreditTests(unittest.TestCase):
    def test_split_after_earlier_points_and_weekend(self):
        friday = date(2027, 1, 8)
        plan = list(installments(friday, friday, 15, 60))
        self.assertEqual(plan, [(friday, 5), (date(2027, 1, 11), 20),
                                (date(2027, 1, 12), 20), (date(2027, 1, 13), 15)])

    def test_weekend_earnings_follow_existing_queue(self):
        monday = date(2027, 1, 11)
        for day in (9, 10):
            weekend = date(2027, 1, day)
            self.assertEqual(list(installments(weekend, weekend, 0, 20)), [(monday, 20)])
            self.assertEqual(list(installments(weekend, monday, 18, 7)),
                             [(monday, 2), (date(2027, 1, 12), 5)])

    def test_all_start_days_and_long_backlogs(self):
        for offset in range(7):
            start = date(2026, 12, 30) + timedelta(days=offset)
            for used in (0, 1, 19, 20, 100):
                for total in (1, 20, 21, 160, 1000):
                    plan = list(installments(start, start, used, total))
                    self.assertEqual(sum(n for _, n in plan), total)
                    self.assertEqual([d for d, _ in plan], sorted(set(d for d, _ in plan)))
                    for d, n in plan:
                        self.assertGreaterEqual(d, start)
                        self.assertLess(d.weekday(), 5)
                        self.assertTrue(0 < n <= 20 - (used if d == start else 0))
