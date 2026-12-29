"""Anonymous timing for the existing single-use scanner. Never inspect the input."""
from pathlib import Path
import time


def _cpu():
    # Container counters include other work in the same group. Invalid or
    # unavailable cgroup v2 data leaves timing intact and the scan unchanged.
    try:
        with Path("/sys/fs/cgroup/cpu.stat").open("rb") as source:
            fields = dict(line.split() for line in source.read(4096).splitlines())
        return tuple(int(fields[k]) for k in (b"usage_usec", b"throttled_usec", b"nr_throttled"))
    except (OSError, ValueError, KeyError):
        return None


def measured_scan(engine, path):
    before = _cpu()
    start = time.monotonic()
    age = max(0, int((start - engine.started) * 1000))
    try:
        result = engine.scan(path)
    finally:
        # Timeouts and exceptions still propagate to the existing gate.
        elapsed = int((time.monotonic() - start) * 1000)
        after = _cpu()
        usage = throttled = periods = -1
        if before and after and all(b >= a >= 0 for a, b in zip(before, after)):
            usage = (after[0] - before[0]) // 1000
            throttled = (after[1] - before[1]) // 1000
            periods = after[2] - before[2]
        print("VERIFYD_SCAN_PROFILE", "age_ms=%d group_cpu_ms=%d throttled_ms=%d "
              "throttled_periods=%d elapsed_ms=%d" %
              (age, usage, throttled, periods, elapsed), flush=True)
    print("VERIFYD_ISOLATED_SCAN_MS", elapsed, flush=True)
    return result
