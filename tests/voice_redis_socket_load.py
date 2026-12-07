"""Isolated 1,200-socket Redis signaling component load test (no user data).

Requires a disposable local Redis, never production. Two independent shared
state nodes and WebSocket listeners exercise actual Redis Pub/Sub, presence,
atomic call transitions and invite cooldown. This is not a full app/media test.
"""
import asyncio
import json
import logging
import os
import statistics
import time
from urllib.parse import urlparse

from redis.asyncio import Redis
from websockets.asyncio.server import serve
from websockets.asyncio.client import connect
from trust_voice_shared_state import VoiceSharedState

N = 1200
URL = os.environ.get("VOICE_LOAD_TEST_REDIS_URL", "")
assert os.environ.get("VOICE_LOAD_TEST_ISOLATED") == "1"
assert urlparse(URL).hostname in ("localhost", "127.0.0.1", "::1")
assert urlparse(URL).path == "/15"

class ListenerWarnings(logging.Handler):
    def __init__(self):
        super().__init__()
        self.interruptions = 0
    def emit(self, record):
        if "event listener interrupted" in record.getMessage():
            self.interruptions += 1

async def main():
    warnings = ListenerWarnings()
    logger = logging.getLogger("verifyd.trust_voice.shared_state")
    logger.addHandler(warnings)
    admin = Redis.from_url(URL)
    assert await admin.dbsize() == 0, "Use an empty disposable Redis DB"
    await admin.aclose()
    sockets = [{}, {}]
    nodes = []
    clients = []
    async def deliver(index, identity, payload):
        ws = sockets[index].get(identity)
        if ws:
            await ws.send(json.dumps(payload))
    for i in range(2):
        async def receive(identity, payload, i=i):
            await deliver(i, identity, payload)
        nodes.append(VoiceSharedState(URL, receive))
    async def handler(ws, index):
        identity = await ws.recv()
        sockets[index][identity] = ws
        try:
            await nodes[index].add_connection(identity)
            await ws.send("ready")
            async for raw in ws:
                data = json.loads(raw)
                await nodes[index].publish_identity_event(data["target"], data["payload"])
        finally:
            sockets[index].pop(identity, None)
            await nodes[index].remove_connection(identity)
    async def a(ws): await handler(ws,0)
    async def b(ws): await handler(ws,1)
    try:
        await asyncio.gather(*(node.start() for node in nodes))
        async with serve(a,"127.0.0.1",0,ping_interval=None) as sa, serve(b,"127.0.0.1",0,ping_interval=None) as sb:
            ports=[sa.sockets[0].getsockname()[1],sb.sockets[0].getsockname()[1]]
            async def attach(i):
                ws=await connect("ws://127.0.0.1:"+str(ports[i%2]),ping_interval=None,open_timeout=30)
                clients.append((i,ws))
                await ws.send("synthetic-"+str(i))
                assert await asyncio.wait_for(ws.recv(),30) == "ready"
            start=time.monotonic()
            for offset in range(0,N,100):
                await asyncio.gather(*(attach(i) for i in range(offset,min(offset+100,N))))
            connections=dict(clients)
            assert len(connections)==N and sum(map(len,sockets))==N
            connect_seconds=time.monotonic()-start
            async def online(i):
                return await nodes[1-i%2].is_online("synthetic-"+str(i))
            for offset in range(0,N,100):
                assert all(await asyncio.gather(*(online(i) for i in range(offset,min(offset+100,N)))))
            # Every socket sends and receives exactly one event across the node boundary.
            async def exchange(i):
                target=i^1
                t=time.monotonic()
                await connections[i].send(json.dumps({"target":"synthetic-"+str(target),"payload":{"synthetic_id":i}}))
                answer=json.loads(await asyncio.wait_for(connections[target].recv(),20))
                assert answer=={"synthetic_id":i}
                return (time.monotonic()-t)*1000
            timings=await asyncio.gather(*(exchange(i) for i in range(N)))
            # Keep all 1,200 sockets present across a heartbeat interval.
            await asyncio.sleep(16)
            after_idle = await asyncio.gather(*(exchange(i) for i in range(N)))
            assert len(after_idle)==N
            assert warnings.interruptions==0, 'Healthy idle Redis listener disconnected'
            for offset in range(0,N,100):
                assert all(await asyncio.gather(*(online(i) for i in range(offset,min(offset+100,N)))))
            async def race(i):
                cid="synthetic-call-"+str(i)
                await nodes[0].put_call({"call_id":cid,"caller_id":"synthetic-"+str(2*i),"callee_id":"synthetic-"+str(2*i+1),"state":"ringing","created_at":time.time()})
                assert (await nodes[1].get_call(cid))["state"]=="ringing"
                results=await asyncio.gather(*(n.update_call(cid,expected_state="ringing",changes={"state":"answered"}) for n in nodes))
                assert sum(x is not None for x in results)==1
                assert (await nodes[1].get_call(cid))["state"]=="answered"
                cooldown=await asyncio.gather(*(n.acquire_invite_cooldown("synthetic-"+str(2*i),3) for n in nodes))
                assert sum(cooldown)==1
                await nodes[0].update_call(cid,expected_state="answered",remove=True)
            for offset in range(0,N//2,30):
                await asyncio.gather(*(race(i) for i in range(offset,min(offset+30,N//2))))
            print(json.dumps({"synthetic_websockets":N,"independent_redis_nodes":2,"cross_node_events_received":len(timings),"atomic_call_races_passed":N//2,"connect_seconds":round(connect_seconds,3),"event_p50_ms":round(statistics.median(timings),2),"event_p95_ms":round(sorted(timings)[int(.95*N)-1],2),"event_p99_ms":round(sorted(timings)[int(.99*N)-1],2),"heartbeat_verified":True,"post_idle_events_received":len(after_idle),"idle_listener_interruptions":warnings.interruptions}),flush=True)
            await asyncio.gather(*(ws.close() for _,ws in clients))
        assert not sockets[0] and not sockets[1]
    finally:
        await asyncio.gather(*(ws.close() for _,ws in clients),return_exceptions=True)
        await asyncio.gather(*(node.close() for node in nodes))
        logger.removeHandler(warnings)

if __name__=="__main__":
    asyncio.run(asyncio.wait_for(main(),timeout=180))
