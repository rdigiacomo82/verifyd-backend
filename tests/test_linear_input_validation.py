"""Differential checks against legacy syntax, including student endpoint contract."""
import ast
import base64
import itertools
import pathlib
import re
import sys
import types
import unittest
from urllib.parse import urlsplit

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from linear_input_validation import legacy_dotted_email, decode_fixed_base64url


def previous_decode(value, size):
    if not re.fullmatch(r"[A-Za-z0-9_-]+={0,2}", value):
        raise ValueError()
    raw = base64.urlsafe_b64decode(value + "=" * ((-len(value)) % 4))
    if len(raw) != size:
        raise ValueError()
    return raw


def result(f, *args):
    try:
        return ("accepted", f(*args))
    except Exception:
        return ("rejected", None)


class FixedInputTests(unittest.TestCase):
    def test_email_exact_equivalence(self):
        samples = ["".join(s) for n in range(6) for s in itertools.product("a@. <>\u00a0", repeat=n)]
        samples += ["synthetic@sample.invalid", "a@a.b.", "名@例.测试", "a@.b", "a@a..", "name+tag@site.test"]
        for value in samples:
            for forbid in (False, True):
                pat = r"[^\s@<>]+@[^\s@<>]+\.[^\s@<>]+" if forbid else r"[^\s@]+@[^\s@]+\.[^\s@]+"
                self.assertEqual(legacy_dotted_email(value, forbid_angle=forbid), bool(re.fullmatch(pat, value)), repr(value))

    def test_webpush_exact_equivalence(self):
        samples = ["".join(s) for n in range(6) for s in itertools.product("Aa0_-=/", repeat=n)]
        for size in (1, 2, 3, 16, 65):
            raw = bytes(range(size))
            canonical = base64.urlsafe_b64encode(raw).decode()
            samples_for_size = samples + [canonical, canonical.rstrip("="), canonical.rstrip("=") + "=", canonical.rstrip("=") + "==", canonical + "=", "A"*1024, "é" + canonical]
            for value in samples_for_size:
                self.assertEqual(result(decode_fixed_base64url,value,size), result(previous_decode,value,size), (size, value[:20]))

    def test_large_inputs_rejected_without_backtracking(self):
        self.assertFalse(legacy_dotted_email("a@" + "a" * 1000000))
        self.assertFalse(legacy_dotted_email("a@" + "." * 1000000 + " "))
        self.assertEqual(result(decode_fixed_base64url, "A" * 1000000,65), ("rejected", None))

    def test_actual_student_endpoint_validation(self):
        source = ast.parse((ROOT / "trust_voice_push.py").read_text())
        func = next(n for n in source.body if isinstance(n,ast.FunctionDef) and n.name == "_student_endpoint")
        class HTTPException(Exception):
            def __init__(self, status, detail):
                self.status_code = status
                self.detail = detail
        ns = dict(_validate_endpoint=lambda x:x, urlsplit=urlsplit, HTTPException=HTTPException)
        exec(compile(ast.Module(body=[func],type_ignores=[]),"trust_voice_push.py","exec"),ns)
        b64 = lambda b:base64.urlsafe_b64encode(b).decode().rstrip("=")
        payload = types.SimpleNamespace(endpoint="https://fcm.googleapis.com/fcm/send/fixture", keys=types.SimpleNamespace(p256dh=b64(bytes([4])+bytes(64)),auth=b64(bytes(16))))
        self.assertEqual(ns["_student_endpoint"](payload),payload.endpoint)
        for bad in ("https://evil.invalid/fcm/send/fixture","https://fcm.googleapis.com.evil.invalid/path"):
            with self.assertRaises(HTTPException) as e:
                ns["_student_endpoint"](types.SimpleNamespace(endpoint=bad, keys=payload.keys))
            self.assertEqual(e.exception.detail,{"error":"invalid_student_push_subscription"})
        for bad in ("A"*10000,b64(bytes(65)),b64(bytes(64))):
            with self.assertRaises(HTTPException):
                ns["_student_endpoint"](types.SimpleNamespace(endpoint=payload.endpoint,keys=types.SimpleNamespace(p256dh=bad,auth=payload.keys.auth)))

if __name__=="__main__":
    unittest.main()
