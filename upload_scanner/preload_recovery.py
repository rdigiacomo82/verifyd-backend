"""Single-consumer supervision of the optional isolated ClamAV preload."""
from pathlib import Path
import tempfile
import time

from upload_scanner.ready_scan import generation
from upload_scanner.staging_runtime import BENIGN, EICAR


_CHECKS = ((BENIGN, "no_detection"), (EICAR, "blocked"))


class PreloadRecovery:
    """Never reuse a scanner between files, even for readiness checks.

    The mailbox loop owns the sole child. During recovery, launch it between
    ticks and let it load while we poll. A real request always takes priority
    and uses the full standard scan while preloading is unverified.
    """
    def __init__(self, engine, *, enabled, clock=time.monotonic):
        self.engine = engine
        self.enabled = enabled
        self.clock = clock
        self.verified = None
        self.attempt = None
        self.index = 0
        self.failures = 0
        self.retry_at = 0
        self.failed_generation = None
        self.failed_at = 0

    def _defer(self):
        self.verified = None
        self.index = 0
        self.failed_generation, self.attempt = self.attempt, None
        self.failed_at = self.clock()
        self.failures = min(self.failures + 1, 5)
        delay = min(3600, 300 * 2 ** (self.failures - 1))
        self.retry_at = self.failed_at + delay
        self.engine.close()
        print("VERIFYD_PRELOAD_UNAVAILABLE retry_seconds", delay, flush=True)

    def _check(self, *, idle=False):
        data, expected = _CHECKS[self.index]
        with tempfile.TemporaryDirectory(prefix="verifyd-ready-") as folder:
            fixture = Path(folder) / "fixture"
            fixture.write_bytes(data)
            fixture.chmod(0o600)
            if (self.engine.db != self.attempt or self.engine.scan(fixture, idle_fixture=idle) != expected
                    or generation() != self.attempt):
                raise RuntimeError("isolated readiness failed")
        self.index += 1
        if self.index == len(_CHECKS):
            self.verified = self.attempt
            self.index = self.failures = 0
            self.retry_at = 0
            print("VERIFYD_ISOLATED_PRELOAD_TESTS_PASS", flush=True)

    def startup(self):
        if not self.enabled:
            return
        try:
            self.attempt = generation()
            if not self.attempt:
                raise RuntimeError("missing definitions")
            for _ in _CHECKS:
                self.engine.prepare()
                self._check()
        except Exception:
            self._defer()

    def replenish(self):
        if not self.enabled:
            return
        try:
            now = self.clock()
            if now < self.retry_at and now - self.failed_at < 30:
                return
            current = generation()
            if now < self.retry_at and current == self.failed_generation:
                return
            if not current:
                self.attempt = current
                raise RuntimeError("missing definitions")
            if self.attempt != current:
                # Never mix results from different signature generations.
                self.verified = None
                self.attempt = current
                self.index = 0
                self.engine.close()
            self.engine.prepare()
            if self.verified is None and now - self.engine.started >= 20:
                self._check(idle=True)
        except Exception:
            self._defer()

    def available(self):
        if not self.enabled or not self.verified or self.engine.proc is None:
            return False
        try:
            return (self.engine.db == self.verified == generation()
                    and self.engine.proc.poll() is None)
        except OSError:
            return False

    def discard(self):
        # Close a child warming up for a fixture before a standard or large
        # scan. No concurrent ClamAV processes, even during recovery.
        self.engine.close()

    def after_scan(self):
        # The poller has already published its results. Use its normal sleep
        # to start loading the next single-use child. Never start two children
        # and never advance the fixture recovery or retry schedule here.
        if self.enabled and self.verified and self.engine.proc is None:
            self.replenish()
