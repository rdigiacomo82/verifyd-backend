"""Offline synthetic tests. No production database, network or mail."""
import ast
import importlib.util
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
import legacy_security as sec
import trust_desk as desk

ROOT=Path(__file__).resolve().parents[1]

class LegacyHardening(unittest.TestCase):
    def test_otp_hash_and_legacy_transition(self):
        code=sec.generate_otp()
        self.assertEqual(len(code),6)
        self.assertTrue(code.isdigit())
        stored=sec.encode_otp(code)
        self.assertNotEqual(stored,code)
        self.assertNotEqual(stored,sec.encode_otp(code))
        self.assertTrue(sec.matches_otp(stored,code))
        other="000000" if code!="000000" else "000001"
        self.assertFalse(sec.matches_otp(stored,other))
        self.assertTrue(sec.matches_otp("123456","123456"))
        self.assertFalse(sec.matches_otp("123456","123457"))
        self.assertFalse(sec.matches_otp("pbkdf2-sha256-v1$bad$bad","123456"))

    def test_zip_normal_and_expansion_limits(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);z=root/"archive.zip"
            with zipfile.ZipFile(z,"w",zipfile.ZIP_DEFLATED) as f:
                f.writestr("sub/example.txt","a"*100)
            with patch.object(desk,"ZIP_FREE_DISK_RESERVE",0):
                self.assertEqual(len(desk.safe_extract_zip(str(z),str(root/"ok"))),1)
                with patch.object(desk,"ZIP_MAX_EXPANDED_BYTES",10):
                    with self.assertRaises(ValueError):desk.safe_extract_zip(str(z),str(root/"too_big"))
                    self.assertFalse(list((root/"too_big").rglob("*.txt")))

    def test_zip_traversal_and_existing_file(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);z=root/"archive.zip";dest=root/"dest";dest.mkdir()
            keep=dest/"keep.txt";keep.write_text("preserve")
            with zipfile.ZipFile(z,"w") as f:f.writestr("keep.txt","replace")
            with self.assertRaises(ValueError):desk.safe_extract_zip(str(z),str(dest))
            self.assertEqual(keep.read_text(),"preserve")
            with zipfile.ZipFile(z,"w") as f:f.writestr("../outside.txt","reject")
            with self.assertRaises(ValueError):desk.safe_extract_zip(str(z),str(dest))
            self.assertFalse((root/"outside.txt").exists())

    def test_one_disk_route_and_source_syntax(self):
        for name in ("main.py","database.py","trust_desk.py","trust_message.py"):
            ast.parse((ROOT/name).read_text())
        main=(ROOT/"main.py").read_text()
        for endpoint in ("admin-disk-usage","admin-disk-cleanup"):
            self.assertEqual(main.count('@app.get("/'+endpoint+'/")'),1)
        self.assertIn("Depends(_legacy_admin_credential)",main)
