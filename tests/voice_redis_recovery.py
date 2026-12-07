"""Disposable local Redis process: real stop/restart, no external providers."""
import asyncio
import json
import os
import socket
import subprocess
import tempfile
import time
from redis.asyncio import Redis
from redis.exceptions import RedisError
import trust_voice_shared_state as shared

assert os.environ.get("VERIFYD_RECOVERY_TEST_ISOLATED") == "1"
# Accelerate presence heartbeat for this isolated component test only.
shared.PRESENCE_HEARTBEAT_SECONDS = 1

async def until(check, timeout=25):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            if await check():
                return
        except (RedisError, OSError):
            pass
        await asyncio.sleep(.2)
    raise AssertionError("Recovery condition timed out")

async def unavailable(action):
    try:
        await action()
    except (RedisError, OSError):
        return
    raise AssertionError("Redis-dependent operation did not fail closed")

async def main():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port = sock.getsockname()[1]
    url = f"redis://127.0.0.1:{port}/15"
    with tempfile.TemporaryDirectory(prefix="verifyd-redis-recovery-") as directory:
        proc = None
        nodes = []
        admin = Redis.from_url(url, socket_connect_timeout=1, socket_timeout=1)
        events = [asyncio.Queue(),asyncio.Queue()]
        expired = asyncio.Queue()
        async def expiration(cid, record):
            await expired.put((cid,record["state"]))
        for i in range(2):
            async def receive(identity,payload,i=i):
                await events[i].put((identity,payload))
            nodes.append(shared.VoiceSharedState(url,receive,expiration))
        cold = shared.VoiceSharedState(url,lambda *_: None)
        async def boot():
            nonlocal proc
            proc = subprocess.Popen(["redis-server","--bind","127.0.0.1","--port",str(port),
                "--dir",directory,"--appendonly","yes","--appendfsync","always","--save",""],
                stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            await until(admin.ping)
            assert proc.poll() is None
        def stop():
            nonlocal proc
            if proc and proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=10)
            proc = None
        async def exchanged(seq):
            await nodes[0].publish_identity_event("synthetic-b",{"seq":seq})
            await nodes[1].publish_identity_event("synthetic-a",{"seq":seq})
            assert await asyncio.wait_for(events[1].get(),3) == ("synthetic-b",{"seq":seq})
            assert await asyncio.wait_for(events[0].get(),3) == ("synthetic-a",{"seq":seq})
        try:
            await boot()
            await asyncio.gather(*(n.start() for n in nodes))
            await nodes[0].add_connection("synthetic-a")
            await nodes[1].add_connection("synthetic-b")
            await exchanged(1)
            cid = "synthetic-persisted-call"
            await nodes[0].put_call({"call_id":cid,"caller_id":"synthetic-a","callee_id":"synthetic-b","state":"ringing","created_at":time.time()})
            stop()
            await unavailable(nodes[0].health)
            await unavailable(lambda:nodes[1].publish_identity_event("synthetic-a",{"seq":"outage"}))
            await unavailable(lambda:nodes[0].add_connection("synthetic-failed"))
            assert "synthetic-failed" not in nodes[0]._local_identity_counts
            await unavailable(cold.start)
            assert cold._redis is None and cold._pubsub is None
            await asyncio.sleep(2)
            await boot()
            await until(nodes[0].health)
            await until(nodes[1].health)
            await cold.start()
            await cold.close()
            async def subscriptions_ready():
                return (await admin.pubsub_numsub(shared.EVENT_CHANNEL))[0][1] >= 2
            await until(subscriptions_ready)
            await until(lambda:nodes[1].is_online("synthetic-a"))
            await until(lambda:nodes[0].is_online("synthetic-b"))
            await exchanged(2)
            assert (await nodes[1].get_call(cid))["state"] == "ringing"
            results = await asyncio.gather(*(n.update_call(cid,expected_state="ringing",changes={"state":"answered"}) for n in nodes))
            assert sum(x is not None for x in results)==1
            await nodes[0].update_call(cid,expected_state="answered",remove=True)
            # Both reapers race for a deliberately expired synthetic call.
            await nodes[0].put_call({"call_id":"expired","caller_id":"synthetic-a","callee_id":"synthetic-b","state":"ringing","created_at":time.time()-31})
            assert await asyncio.wait_for(expired.get(),10)==("expired","missed")
            await asyncio.sleep(2)
            assert expired.empty()
            await nodes[1].remove_connection("synthetic-b")
            await asyncio.sleep(2)
            assert not await nodes[0].is_online("synthetic-b")
            assert events[0].empty() and events[1].empty()
            print(json.dumps({"redis_restart":"passed","outage_fail_closed":True,"cold_start_recovered":True,"presence_recovered":True,"bidirectional_pubsub_recovered":True,"persisted_call_transition_winners":1,"expiry_handler_calls":1,"disconnected_presence_removed":True,"outage_events_replayed":False}),flush=True)
        finally:
            await asyncio.gather(*(n.close() for n in nodes),cold.close(),return_exceptions=True)
            await admin.aclose()
            stop()

if __name__ == "__main__":
    asyncio.run(asyncio.wait_for(main(),timeout=100))
