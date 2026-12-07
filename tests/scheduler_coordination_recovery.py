"""Real disposable PostgreSQL; no provider calls or user records."""
import multiprocessing as mp
import os
import time
from urllib.parse import urlparse

assert os.environ.get("VERIFYD_RECOVERY_TEST_ISOLATED") == "1"
url = urlparse(os.environ["DATABASE_URL"])
assert url.hostname == "127.0.0.1" and url.path == "/verifyd_recovery_ci"

from scheduler_coordination import run_coordinated, _ALLOWED

def owner(ready, release):
    def task():
        ready.set()
        assert release.wait(20)
    run_coordinated("school-incident", task)

def contender(barrier, results):
    barrier.wait(15)
    results.put(run_coordinated("keepalive", lambda: "ping", min_interval=480))

def fail():
    raise ValueError("synthetic callback failure")

def main():
    ctx = mp.get_context("spawn")
    ready, release = ctx.Event(), ctx.Event()
    p = ctx.Process(target=owner, args=(ready, release))
    p.start()
    try:
        assert ready.wait(20)
        assert run_coordinated("school-incident", lambda: "duplicate") is None
        assert run_coordinated("school-mail", lambda: "independent") == "independent"
        # An abruptly killed process releases its PostgreSQL session lock.
        p.terminate()
        p.join(10)
        assert not p.is_alive()
        end = time.monotonic() + 10
        while time.monotonic() < end:
            if run_coordinated("school-incident", lambda: "recovered") == "recovered":
                break
            time.sleep(.1)
        else:
            raise AssertionError("dead scheduler lock not released")
    finally:
        if p.is_alive():
            release.set()
            p.join(5)
            if p.is_alive():
                p.kill()
                p.join()
    for name in sorted(_ALLOWED):
        try:
            run_coordinated(name, fail)
        except ValueError:
            pass
        else:
            raise AssertionError("callback failure swallowed")
        assert run_coordinated(name, lambda: "released") == "released"
    barrier, results = ctx.Barrier(2), ctx.Queue()
    processes = [ctx.Process(target=contender, args=(barrier,results)) for _ in range(2)]
    for p in processes: p.start()
    try:
        values = [results.get(timeout=20) for _ in processes]
        for p in processes:
            p.join(10)
            assert p.exitcode == 0
        assert values.count("ping") == 1 and values.count(None) == 1
        assert run_coordinated("keepalive",lambda:"duplicate",min_interval=480) is None
        # A reservation survives process exit; explicit expiry permits a new tick.
        from database import get_db
        with get_db() as conn:
            conn.cursor().execute("UPDATE verifyd_scheduler_ticks SET next_run_at=clock_timestamp()-INTERVAL '1 second' WHERE name='keepalive'")
        assert run_coordinated("keepalive",lambda:"next",min_interval=480) == "next"
    finally:
        for p in processes:
            if p.is_alive(): p.kill(); p.join()
    print("PASS: two-process exclusion, lock release on process death and callback failure, independent job keys, durable keepalive reservation and next interval", flush=True)

if __name__ == "__main__":
    main()
