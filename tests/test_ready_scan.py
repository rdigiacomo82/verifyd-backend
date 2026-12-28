"""Verify the isolated engine protocol with synthetic inputs."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from upload_scanner.ready_scan import ReadyScan, NETWORK_GUARD


class EngineTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)/"sample"
        self.path.write_bytes(b'abc')
        self.path.chmod(0o600)
        self.engine = ReadyScan()
        self.addCleanup(self.engine.close)

    @patch('upload_scanner.ready_scan.generation', return_value=('current',))
    @patch('upload_scanner.ready_scan.subprocess.Popen')
    def test_path_and_status(self, launch, db):
        proc = launch.return_value
        proc.poll.return_value = None
        ok = os.fsencode(self.path) + b': OK\n'
        for code, output, expected in ((0,ok,'no_detection'), (0,b'','inconclusive'),
                                        (0,b'else: OK','inconclusive'),(1,b'', 'blocked'),
                                        (2,ok,'inconclusive')):
            self.engine.prepare()
            cmd = launch.call_args.args[0]
            self.assertIn(NETWORK_GUARD,cmd)
            self.assertIn('--alert-exceeds-max=yes',cmd)
            self.assertIn('--alert-encrypted=yes',cmd)
            self.assertIn('--fail-if-cvd-older-than=1',cmd)
            self.assertNotIn('AWS_SECRET_ACCESS_KEY',launch.call_args.kwargs['env'])
            proc.returncode = code
            proc.communicate.return_value = (output,None)
            self.assertEqual(self.engine.scan(self.path),expected)
            self.assertIsNone(self.engine.proc)
        self.assertEqual(launch.call_count,5)

    @patch('upload_scanner.ready_scan.generation', return_value=('current',))
    @patch('upload_scanner.ready_scan.subprocess.Popen')
    def test_expired_replaced_or_public(self, launch, db):
        launch.return_value.poll.return_value = None
        self.engine.prepare()
        self.engine.started -= 1900
        self.assertEqual(self.engine.scan(self.path),'inconclusive')
        self.engine.prepare()
        db.return_value = ('replacement',)
        self.assertEqual(self.engine.scan(self.path),'inconclusive')
        self.engine.prepare()
        self.path.chmod(0o644)
        self.assertEqual(self.engine.scan(self.path),'inconclusive')
        launch.return_value.communicate.assert_not_called()
