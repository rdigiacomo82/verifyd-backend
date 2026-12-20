"""Isolated tests: no real users, storage, or production credentials."""
import errno
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from upload_scanner import staging_runtime as runtime

class DeploymentSandboxTests(unittest.TestCase):
    def test_parser_child_cannot_create_network_socket(self):
        if sys.platform != "linux":
            self.skipTest("Deployment is Linux only")
        code = """import socket, errno
from upload_scanner.scan_network_guard import restrict_network
before=socket.socket();before.close()
restrict_network()
for family in (socket.AF_INET,socket.AF_INET6,socket.AF_UNIX):
    try: socket.socket(family)
    except OSError as e: assert e.errno == errno.EPERM, e
    else: raise AssertionError("socket access allowed")
"""
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
    
    def test_only_fixed_synthetic_fixtures_reach_engine(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "sample"
            with patch.object(runtime, "scan_file", return_value="blocked") as engine:
                for fixture in runtime.FIXTURES.values():
                    path.write_bytes(fixture)
                    self.assertEqual(runtime.synthetic_scan(path), "blocked")
                self.assertEqual(engine.call_count, len(runtime.FIXTURES))
                for other in (b"not an approved fixture", b"x"*10000):
                    path.write_bytes(other)
                    self.assertEqual(runtime.synthetic_scan(path), "inconclusive")
                self.assertEqual(engine.call_count, len(runtime.FIXTURES))

if __name__ == "__main__":
    unittest.main()
