"""Run with fakeredis in an isolated test environment."""
import unittest
from concurrent.futures import ThreadPoolExecutor
import fakeredis
from fastapi import HTTPException
from safety_pair import Action, process, NS


class PairTest(unittest.TestCase):
    def setUp(self):
        self.db = fakeredis.FakeRedis(decode_responses=True)

    def call(self, op, who=None, **kw):
        if who:
            kw.update(token=who["token"], code=who["code"])
        return process(self.db, Action(op=op, **kw), "test")

    def test_flow(self):
        for role in ("Student", "Guardian", "Staff"):
            a = self.call("start")
            code = a["code"]
            b = self.call("join", code=code, role=role)
            self.assertNotEqual(a["myId"], b["myId"])
            self.assertEqual(self.call("status", a)["peerId"], b["myId"])
            for op, who in (("send", b), ("ack", a), ("clear", b)):
                with self.assertRaises(HTTPException):
                    self.call(op, who)
            self.call("send", a)
            self.assertEqual(self.call("status", b)["stage"], "alert")
            with self.assertRaises(HTTPException):
                self.call("ack", b, seq=0)
            self.call("ack", b, seq=1)
            self.assertEqual(self.call("status", a)["stage"], "ack")
            self.call("clear", a, seq=1)
            self.assertEqual(self.call("status", b)["stage"], "clear")
            self.assertGreater(self.db.ttl(NS+code), 0)
            self.call("end", b)
            with self.assertRaises(HTTPException):
                self.call("status", a)

    def test_exclusive(self):
        a = self.call("start")
        def attempt(_):
            try:
                return self.call("join", code=a["code"])
            except HTTPException:
                return None
        with ThreadPoolExecutor(4) as pool:
            self.assertEqual(sum(bool(v) for v in pool.map(attempt,range(4))),1)
        other = self.call("start")
        with self.assertRaises(HTTPException):
            self.call("status", token=a["token"], code=other["code"])
        self.db.delete(NS+a["code"])
        with self.assertRaises(HTTPException):
            self.call("status", a)
