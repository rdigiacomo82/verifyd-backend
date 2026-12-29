"""One prestarted, network-restricted clamscan per small file; single consumer."""
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import time

from upload_scanner.service import NETWORK_GUARD, MAX_BYTES, SCAN_TIMEOUT_SECONDS


def generation():
    # A refresh invalidates an idle process even before the time limit.
    return tuple(sorted((p.name, s.st_ino, s.st_mtime_ns, s.st_size)
                        for p in Path('/var/lib/clamav').iterdir()
                        if p.suffix in ('.cvd', '.cld', '.cud') for s in [p.stat()]))


class ReadyScan:
    def __init__(self):
        self.proc = None
        self.folder = None

    def close(self):
        p = self.proc
        if p is not None:
            if p.poll() is None:
                p.kill()
            p.wait()
            p.stdin.close()
            p.stdout.close()
            self.proc = None
        if self.folder:
            self.folder.cleanup()
            self.folder = None

    def prepare(self):
        if self.proc is not None and self.proc.poll() is not None:
            raise RuntimeError("idle engine exited")
        if self.proc and self.proc.poll() is None and time.monotonic()-self.started < 1800:
            return
        self.close()
        self.db = generation()
        if not self.db:
            raise RuntimeError('no database')
        self.folder = tempfile.TemporaryDirectory(prefix='ready-scan-')
        root = self.folder.name
        self.started = time.monotonic()
        # The engine loads signatures before consuming the single path.
        # One day at launch plus 30 min idle stays below the two-day ceiling.
        self.proc = subprocess.Popen([
            sys.executable, '-I', NETWORK_GUARD, '--no-summary', '--alert-encrypted=yes',
            '--alert-exceeds-max=yes', '--fail-if-cvd-older-than=1',
            '--max-filesize=32M', '--max-scansize=128M', '--max-files=1000',
            '--max-recursion=8', '--follow-file-symlinks=0', '--follow-dir-symlinks=0',
            '--file-list=/dev/stdin',
        ], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
           cwd=root, env={'PATH':'/usr/bin:/bin', 'HOME':root, 'TMPDIR':root, 'LANG':'C'})

    def scan(self, path, *, idle_fixture=False):
        try:
            info = path.lstat()
            if (not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= MAX_BYTES
                    or info.st_uid != os.geteuid() or info.st_nlink != 1 or info.st_mode & 0o077
                    or not path.is_absolute() or path.name not in ('sample', 'fixture')
                    or not self.proc or self.proc.poll() is not None
                    or not 0 <= time.monotonic()-self.started < 1800 or self.db != generation()):
                return 'inconclusive'
            raw = os.fsencode(path)
            if b'\n' in raw or b'\r' in raw:
                return 'inconclusive'
            # Idle readiness checks must yield promptly to the polling loop.
            # No production scan or startup check gets a shorter deadline.
            timeout = 3 if idle_fixture and path.name == "fixture" else SCAN_TIMEOUT_SECONDS
            out, _ = self.proc.communicate(raw+b'\n', timeout=timeout)
            if self.proc.returncode == 1:
                return 'blocked'
            # Empty file lists and skipped files must never count as scanned.
            if (self.proc.returncode == 0 and out.splitlines() == [raw+b': OK']
                    and generation() == self.db):
                return 'no_detection'
            return 'inconclusive'
        finally:
            self.close()
